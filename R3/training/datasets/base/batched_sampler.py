import numpy as np
import torch
from torch.utils.data import BatchSampler, Sampler
import torch.utils.data


class CustomRandomSampler(Sampler):
    """Random sampling under a constraint: each sample in the batch has the same feature,
    which is chosen randomly from a known pool of 'features' for each batch.

    For instance, the 'feature' could be the image aspect-ratio.

    The index returned is a tuple (sample_idx, feat_idx).
    This sampler ensures that each series of `batch_size` indices has the same `feat_idx`.
    """

    def __init__(
        self,
        dataset,
        batch_size,
        pool_size,
        min_view_size,  # 2 if not fixed_length else num_of_views. support paired pre-training first.
        max_view_size,
        world_size,
        # rank,
        warmup=1,
        drop_last=True,
    ):
        # st()
        self.batch_size = batch_size
        self.world_size = world_size
        self.pool_size = pool_size  # 10, num_of_aspect_ratios == len(self._resolutions)
        self.min_view_size = min_view_size
        self.max_view_size = max_view_size
        self.drop_last = drop_last
        self.len_dataset = N = len(dataset)
        self.total_size = N

        self.epoch = None
        self.epochf = 0.0
        self._resume_epoch = None
        self._resume_samples_yielded = 0
        self._samples_yielded = 0

    def __len__(self):
        return self.total_size

    def set_epoch(self, epoch):
        epoch = int(epoch)
        if self.epoch != epoch:
            self.epoch = epoch
            if self._resume_epoch != epoch:
                self._resume_epoch = None
                self._resume_samples_yielded = 0
                self._samples_yielded = 0

    def set_indices(self, indices):
        """Set indices from DistributedSampler to ensure each GPU gets a unique subset"""
        self.indices = indices

    def state_dict(self):
        """Return sampler progress so a checkpoint can resume mid-epoch."""
        return {
            "epoch": self.epoch,
            "samples_yielded": self._samples_yielded,
        }

    def load_state_dict(self, state_dict):
        """Restore sampler progress from a checkpoint."""
        self.epoch = state_dict.get("epoch")
        self._resume_epoch = self.epoch
        self._resume_samples_yielded = int(state_dict.get("samples_yielded", 0))
        self._samples_yielded = self._resume_samples_yielded

    def __iter__(self):
        if self.epoch is None:
            raise ValueError(
                "Epoch number not set. Please call 'set_epoch(epoch)' before iterating."
            )

        seed = (int(torch.initial_seed()) + int(self.epoch) + 788) % (2**32)
        rng = np.random.default_rng(seed=seed)
        # random indices (will restart from 0 if not drop_last)
        sample_idxs = np.arange(self.total_size)  # dataset lengths
        rng.shuffle(sample_idxs)
        # random feat_idxs (same across each batch)
        n_batches = (self.total_size + self.batch_size - 1) // self.batch_size
        if self.pool_size > 1:
            p = np.ones(self.pool_size)
            p[: self.pool_size // 2] *= (
                2  # the first half ratios have double probability to be trained on.
            )
            p = p / p.sum()
            _feat_idxs = rng.choice(
                self.pool_size, size=n_batches, p=p
            )  # each batch being designated into a ratio
        else:
            _feat_idxs = rng.integers(self.pool_size, size=n_batches)
        # st()
        _feat_idxs = np.broadcast_to(
            _feat_idxs[:, None], (n_batches, self.batch_size)
        )  # broadcast to (n_batches, self.batch_size)
        _feat_idxs = _feat_idxs.ravel()[: self.total_size]  # flatten
        # st()
        _view_idxs = rng.integers(
            self.min_view_size,  # get random integeres from low to high
            self.max_view_size + 1,
            size=n_batches,
        )  # ValueError: low >= high
        _view_idxs = np.broadcast_to(_view_idxs[:, None], (n_batches, self.batch_size))
        _view_idxs = _view_idxs.ravel()[: self.total_size]
        # st()
        # print('sample_idxs ', sample_idxs)
        # print('_feat_idxs ', _feat_idxs)
        # print('_view_idxs ', _view_idxs)
        # st()

        idxs = np.c_[sample_idxs, _feat_idxs, _view_idxs]
        start_idx = min(self._resume_samples_yielded, len(idxs))
        self._samples_yielded = start_idx

        for idx in idxs[start_idx:]:
            self._samples_yielded += 1
            yield tuple(idx)


class BatchedRandomSampler(BatchSampler):
    """Batch sampler that groups indices from RandomSampler into batches."""

    def __init__(self, sampler: CustomRandomSampler, batch_size, drop_last=True):
        self.sampler = sampler  # An instance of RandomSampler
        self.batch_size = batch_size
        self.drop_last = drop_last
        # self.set_epoch(0)

    def set_epoch(self, epoch):
        self.sampler.set_epoch(epoch)

    def state_dict(self):
        """Return the wrapped sampler state for checkpoint resume."""
        return self.sampler.state_dict()

    def load_state_dict(self, state_dict):
        """Restore the wrapped sampler state from a checkpoint."""
        self.sampler.load_state_dict(state_dict)


class DynamicBatchedRandomSampler:
    """Random sampling with dynamic batch size.
    The batch size is determined by the number of views to keep the total number of images constant.
    The returned batch is a list of tuples [(sample_idx, feat_idx, view_idx), ...].
    """

    def __init__(
        self,
        dataset,
        pool_size,
        min_view_size,
        max_view_size,
        max_num_of_images_per_gpu,
        world_size=1,
        rank=0,
        drop_last=True,
        shuffle=True,
        max_waste_fraction=0.05,
    ):
        self.world_size = world_size
        self.rank = rank
        self.pool_size = pool_size
        self.min_view_size = min_view_size
        self.max_view_size = max_view_size
        self.max_num_of_images_per_gpu = max_num_of_images_per_gpu
        self.max_waste_fraction = max_waste_fraction
        self.drop_last = drop_last
        self.shuffle = shuffle
        self.len_dataset = N = len(dataset)
        self.total_size = N
        self.epoch = None
        self._resume_epoch = None
        self._resume_batches_yielded = 0
        self._batches_yielded = 0

        self._candidates = self._build_candidates()
        if not self._candidates:
            raise ValueError(
                "No (batch_size, view_size) bucket fits "
                f"min={min_view_size}, max={max_view_size}, "
                f"budget={max_num_of_images_per_gpu}, waste≤{max_waste_fraction:.0%}."
            )
        self.batch_size = max(bs for bs, _, _ in self._candidates)

    def _build_candidates(self):
        # Each bucket = (batch_size, v_min, v_max). For batch_size bs, the largest
        # view that fits is max_num // bs; the smallest that keeps waste ≤ fraction
        # of max_num is ceil((max_num - waste_budget) / bs). Restrict to the
        # configured [min_view_size, max_view_size] window. Buckets whose
        # intersection is empty are dropped, leaving exactly the (bs, v) pairs
        # __iter__ may emit. Sampling then picks a bucket uniformly (so batch_size
        # is uniform across the valid set) and a view uniformly within it.
        max_num = self.max_num_of_images_per_gpu
        waste_budget = int(max_num * self.max_waste_fraction)
        buckets = []
        for bs in range(1, max_num + 1):
            v_hi_full = max_num // bs
            if v_hi_full < self.min_view_size:
                break
            v_lo = (max_num - waste_budget + bs - 1) // bs
            v_lo = max(v_lo, self.min_view_size)
            v_hi = min(v_hi_full, self.max_view_size)
            if v_lo <= v_hi:
                buckets.append((bs, v_lo, v_hi))
        return buckets

    def __len__(self):
        # Buckets are uniform over batch_sizes, so expected batch_size is the mean.
        expected_batch_size = sum(bs for bs, _, _ in self._candidates) / len(self._candidates)
        total_batches = int(self.total_size / expected_batch_size)
        return total_batches // self.world_size

    def set_epoch(self, epoch):
        epoch = int(epoch)
        if self.epoch != epoch:
            self.epoch = epoch
            if self._resume_epoch != epoch:
                self._resume_epoch = None
                self._resume_batches_yielded = 0
                self._batches_yielded = 0

    def state_dict(self):
        """Return batch progress so a checkpoint can resume mid-epoch."""
        return {
            "epoch": self.epoch,
            "batches_yielded": self._batches_yielded,
        }

    def load_state_dict(self, state_dict):
        """Restore batch progress from a checkpoint."""
        self.epoch = state_dict.get("epoch")
        self._resume_epoch = self.epoch
        self._resume_batches_yielded = int(state_dict.get("batches_yielded", 0))
        self._batches_yielded = self._resume_batches_yielded

    def __iter__(self):
        if self.epoch is None:
            raise ValueError(
                "Epoch number not set. Please call 'set_epoch(epoch)' before iterating."
            )
        # Build the full (rank-independent) batch list deterministically, then shard so every
        # rank yields the SAME number of batches. The previous per-rank counting let the
        # drop_last tail stop late-owning ranks one batch short, which desynced DDP collectives
        # at epoch boundaries (NCCL allreduce timeout). All ranks share the same rng/draw stream,
        # so global_batches is identical across ranks; truncating to a multiple of world_size and
        # striding by rank guarantees equal per-rank counts.
        seed = (int(torch.initial_seed()) + int(self.epoch) + 788) % (2**32)
        rng = np.random.default_rng(seed=seed)
        sample_idxs = np.arange(self.total_size)
        if self.shuffle:
            rng.shuffle(sample_idxs)

        global_target = len(self) * self.world_size  # cap each rank at len(self) batches
        global_batches = []
        idx = 0
        while idx < len(sample_idxs) and len(global_batches) < global_target:
            bucket_idx = int(rng.integers(0, len(self._candidates)))
            batch_size, v_lo, v_hi = self._candidates[bucket_idx]
            view_size = int(rng.integers(v_lo, v_hi + 1))
            if self.pool_size > 1:
                p = np.ones(self.pool_size)
                p[: self.pool_size // 2] *= 2
                p = p / p.sum()
                feat_idx = rng.choice(self.pool_size, p=p)
            else:
                feat_idx = 0

            if idx + batch_size > len(sample_idxs):
                if self.drop_last:
                    break
                batch_size = len(sample_idxs) - idx

            global_batches.append(
                [(int(sample_idxs[idx + i]), int(feat_idx), int(view_size)) for i in range(batch_size)]
            )
            idx += batch_size

        # Drop the tail so the count is divisible by world_size -> equal per-rank counts.
        n_full = (len(global_batches) // self.world_size) * self.world_size
        my_batches = global_batches[self.rank : n_full : self.world_size]

        resume_batches = min(self._resume_batches_yielded, len(my_batches))
        self._batches_yielded = resume_batches
        for batches_seen, batch in enumerate(my_batches, start=1):
            if batches_seen <= resume_batches:
                continue
            self._batches_yielded = batches_seen
            yield batch


def round_by(total, multiple, up=False):
    if up:
        total = total + multiple - 1
    return (total // multiple) * multiple
