import os
import shutil
from pathlib import Path
from typing import Any

from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.utilities.rank_zero import rank_zero_info, rank_zero_warn
from typing_extensions import override


class ResumeSafeModelCheckpoint(ModelCheckpoint):
    """ModelCheckpoint variant that does not duplicate a save after resume.

    Lightning tracks the last saved global step in memory, but the base
    ModelCheckpoint callback does not serialize that value. With gradient
    accumulation, a resumed run can therefore save again at the restored
    global_step before the next optimizer step, replacing ``last.ckpt`` with a
    checkpoint whose dataloader state only reflects the post-resume batches.
    """

    @property
    @override
    def state_key(self) -> str:
        return (
            "ModelCheckpoint"
            + repr(
                {
                    "monitor": self.monitor,
                    "mode": self.mode,
                    "every_n_train_steps": self._every_n_train_steps,
                    "every_n_epochs": self._every_n_epochs,
                    "train_time_interval": self._train_time_interval,
                }
            )
        )

    @override
    def state_dict(self) -> dict[str, Any]:
        state = super().state_dict()
        state["last_global_step_saved"] = self._last_global_step_saved
        return state

    @override
    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        super().load_state_dict(state_dict)
        self._last_global_step_saved = int(state_dict.get("last_global_step_saved", 0))

    @override
    def on_train_start(self, trainer, pl_module) -> None:
        super().on_train_start(trainer, pl_module)
        if self._last_global_step_saved == 0 and trainer.global_step > 0:
            self._last_global_step_saved = trainer.global_step


class LocalMirrorModelCheckpoint(ResumeSafeModelCheckpoint):
    """Write checkpoints locally, then mirror complete files to another directory.

    The local checkpoint write stays on the node-local filesystem so a slow or
    flaky network filesystem does not crash training. Mirroring failures are
    reported as warnings and can be retried by the next checkpoint.
    """

    def __init__(
        self,
        *args: Any,
        remote_dirpath: str | None = None,
        keep_last_n_checkpoints: int | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.remote_dirpath = remote_dirpath
        self.keep_last_n_checkpoints = keep_last_n_checkpoints
        if self.remote_dirpath:
            self.remote_dirpath = os.path.abspath(os.path.expanduser(self.remote_dirpath))

    @override
    def _save_checkpoint(self, trainer, filepath: str) -> None:
        super()._save_checkpoint(trainer, filepath)
        if trainer.is_global_zero:
            self._mirror_checkpoint(filepath)
            self._cleanup_old_checkpoints(self.dirpath)
            self._cleanup_old_checkpoints(self.remote_dirpath)
        trainer.strategy.barrier()

    def _mirror_checkpoint(self, filepath: str) -> None:
        if not self.remote_dirpath:
            return

        source = Path(filepath)
        if not source.is_file():
            return

        remote_dir = Path(self.remote_dirpath)
        remote_dir.mkdir(parents=True, exist_ok=True)
        destination = remote_dir / source.name
        tmp_destination = remote_dir / f".{source.name}.tmp.{os.getpid()}"

        try:
            shutil.copy2(source, tmp_destination)
            os.replace(tmp_destination, destination)
            rank_zero_info(f"Mirrored checkpoint to {destination}")
        except OSError as exc:
            try:
                tmp_destination.unlink(missing_ok=True)
            except OSError:
                pass
            rank_zero_warn(f"Failed to mirror checkpoint {source} to {destination}: {exc}")

    def _cleanup_old_checkpoints(self, dirpath: str | None) -> None:
        keep = self.keep_last_n_checkpoints
        if not dirpath or keep is None or keep < 0:
            return

        path = Path(dirpath)
        if not path.is_dir():
            return

        checkpoints = [
            ckpt
            for ckpt in path.glob("*.ckpt")
            if ckpt.is_file() and not ckpt.name.startswith(self.CHECKPOINT_NAME_LAST)
        ]
        checkpoints.sort(key=lambda ckpt: (ckpt.stat().st_mtime, ckpt.name), reverse=True)

        for old_ckpt in checkpoints[keep:]:
            try:
                old_ckpt.unlink()
                rank_zero_info(f"Removed old checkpoint {old_ckpt}")
            except OSError as exc:
                rank_zero_warn(f"Failed to remove old checkpoint {old_ckpt}: {exc}")
