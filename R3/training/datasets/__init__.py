# ruff: noqa: F401, F403

from concurrent.futures import ThreadPoolExecutor, as_completed

import torch
from torch.utils.data.distributed import DistributedSampler

from .utils.transforms import *
from .base.batched_sampler import BatchedRandomSampler  # noqa
from .base.stateful_dataloader import StatefulDataLoader
from .arkitscenes import ARKitScenes_Multi  # noqa
from .arkitscenes_highres import ARKitScenesHighRes_Multi
from .co3d import Co3d_Multi  # noqa
from .dl3dv import DL3DV_Multi
from .dynamic_replica import DynamicReplica
from .hypersim import HyperSim_Multi
from .kitti360 import KITTI360_Multi
from .mapfree import MapFree_Multi
from .mvs_synth import MVS_Synth_Multi
from .omniworld_game import OmniWorldGame_Multi
from .scannet import ScanNet_Multi
from .scannetpp import ScanNetpp_Multi  # noqa
from .spring import Spring
from .tartanair import TartanAir_Multi
from .tartanground import TartanGround_Multi
from .vkitti2 import VirtualKITTI2_Multi  # noqa
from .wildrgbd import WildRGBD_Multi  # noqa

# from spann3r, slam3r
from .project_aria_seq import Aria_Seq


def _parse_dataset_specs(dataset_string):
    """Split a '+'-concatenated dataset string into individual specs.

    Respects parentheses so that '+' inside constructor args
    (e.g. nested expressions) are not treated as separators.
    """
    specs = []
    depth = 0
    current = []
    for char in dataset_string:
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        if char == "+" and depth == 0:
            specs.append("".join(current).strip())
            current = []
        else:
            current.append(char)
    last = "".join(current).strip()
    if last:
        specs.append(last)
    return specs


def _init_single_dataset(spec_string):
    """Instantiate one dataset from its spec string."""
    return eval(spec_string)


def _init_datasets_parallel(dataset_string):
    """Instantiate all datasets in a '+'-concatenated string in parallel."""
    specs = _parse_dataset_specs(dataset_string)
    if len(specs) == 1:
        return eval(specs[0])

    datasets = [None] * len(specs)
    with ThreadPoolExecutor(max_workers=min(len(specs), 8)) as executor:
        future_to_idx = {executor.submit(_init_single_dataset, spec): i for i, spec in enumerate(specs)}
        for future in as_completed(future_to_idx):
            idx = future_to_idx[future]
            datasets[idx] = future.result()  # propagates exceptions

    # Reproduce the CatDataset chain that eval("A + B + C") would create
    result = datasets[0]
    for ds in datasets[1:]:
        result = result + ds  # uses EasyDataset.__add__ -> CatDataset
    return result


def get_data_loader(
    dataset,
    batch_size,
    num_workers=8,
    shuffle=True,
    drop_last=True,
    pin_mem=True,
    persistent_workers=False,
    multiprocessing_context=None,
    max_num_of_images_per_gpu=None,
    use_dynamic_sampler=False,
    min_sequence_length=None,
    max_sequence_length=None,
    prefetch_factor=None,
):
    from R3.training.utils.misc import get_world_size, get_rank

    # pytorch dataset
    if isinstance(dataset, str):
        dataset = _init_datasets_parallel(dataset)

    world_size = get_world_size()
    rank = get_rank()

    # try:
    try:
        sampler = dataset.make_sampler(
            batch_size,
            shuffle=shuffle,
            world_size=world_size,
            rank=rank,
            drop_last=drop_last,
            max_num_of_images_per_gpu=max_num_of_images_per_gpu,
            use_dynamic_sampler=use_dynamic_sampler,
            max_sequence_length=max_sequence_length,
            min_sequence_length=min_sequence_length,
        )
        batch_sampler = sampler
        sampler = None
    except Exception:
        # not avail for this dataset
        batch_sampler = None
        if torch.distributed.is_initialized():
            sampler = torch.utils.data.DistributedSampler(
                dataset,
                num_replicas=world_size,
                rank=rank,
                shuffle=shuffle,
                drop_last=drop_last,
            )
        elif shuffle:
            sampler = torch.utils.data.RandomSampler(dataset)
        else:
            sampler = torch.utils.data.SequentialSampler(dataset)

    if batch_sampler is not None:
        dataloader_kwargs = dict(
            dataset=dataset,
            batch_sampler=batch_sampler,
            num_workers=num_workers,
            pin_memory=pin_mem,
            persistent_workers=persistent_workers,
            multiprocessing_context=multiprocessing_context,
        )
        if num_workers > 0 and prefetch_factor is not None:
            dataloader_kwargs["prefetch_factor"] = prefetch_factor
        data_loader = StatefulDataLoader(
            **dataloader_kwargs,
        )
    else:
        dataloader_kwargs = dict(
            dataset=dataset,
            sampler=sampler,
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=pin_mem,
            drop_last=drop_last,
            persistent_workers=persistent_workers,
            multiprocessing_context=multiprocessing_context,
        )
        if num_workers > 0 and prefetch_factor is not None:
            dataloader_kwargs["prefetch_factor"] = prefetch_factor
        data_loader = StatefulDataLoader(
            **dataloader_kwargs,
        )

    return data_loader
