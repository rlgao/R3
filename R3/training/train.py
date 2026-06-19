# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
import os
import sys

os.environ["NUMEXPR_MAX_THREADS"] = "64"
os.environ["NUMEXPR_NUM_THREADS"] = "64"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
from typing import Any, Dict, List, Optional, Tuple

import hydra
import lightning as L
import rootutils
import signal  # noqa: F401
from lightning import Callback, LightningDataModule, LightningModule, Trainer
from lightning.pytorch.loggers import Logger
from omegaconf import DictConfig, OmegaConf

_TRAINING_ROOT = rootutils.setup_root(__file__, indicator=".project-root", pythonpath=False)
_REPO_ROOT = _TRAINING_ROOT.parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
os.environ["PROJECT_ROOT"] = str(_REPO_ROOT)
# The marker lives in R3/training so Hydra can find packaged training configs.
# Add the repository root explicitly so `python R3/training/train.py ...` works
# from a source checkout before `pip install -e .`.

from R3.training.training_utils import (  # noqa: E402
    RankedLogger,
    extras,
    get_metric_value,
    instantiate_callbacks,
    instantiate_loggers,
    log_hyperparameters,
    task_wrapper,
)

log = RankedLogger(__name__, rank_zero_only=True)


def python_eval_resolver(code: str):
    return eval(code)


# Register the resolver with OmegaConf
# usage: ${python_code:1 + 1} in yaml
OmegaConf.register_new_resolver("python_eval", python_eval_resolver)


@task_wrapper
def train(cfg: DictConfig) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Trains the model. Can additionally evaluate on a testset, using best weights obtained during
    training.

    This method is wrapped in optional @task_wrapper decorator, that controls the behavior during
    failure. Useful for multiruns, saving info about the crash, etc.

    :param cfg: A DictConfig configuration composed by Hydra.
    :return: A tuple with metrics and dict with all instantiated objects.
    """
    # set seed for random number generators in pytorch, numpy and python.random
    if cfg.get("seed"):
        L.seed_everything(cfg.seed, workers=True)

    log.info(f"Instantiating datamodule <{cfg.data.data_module._target_}>")
    datamodule: LightningDataModule = hydra.utils.instantiate(cfg.data.data_module)

    log.info(f"Instantiating model <{cfg.model._target_}>")
    model: LightningModule = hydra.utils.instantiate(cfg.model)

    log.info("Instantiating callbacks...")
    callbacks: List[Callback] = instantiate_callbacks(cfg.get("callbacks"))

    log.info("Instantiating loggers...")
    logger: List[Logger] = instantiate_loggers(cfg.get("logger"))

    log.info(f"Instantiating trainer <{cfg.trainer._target_}>")
    trainer: Trainer = hydra.utils.instantiate(cfg.trainer, callbacks=callbacks, logger=logger)

    object_dict = {
        "cfg": cfg,
        "datamodule": datamodule,
        "model": model,
        "callbacks": callbacks,
        "logger": logger,
        "trainer": trainer,
    }

    if logger:
        log.info("Logging hyperparameters!")
        log_hyperparameters(object_dict)

    if cfg.get("train"):
        # Only auto-resume when the user did not request an explicit checkpoint path.
        ckpt_path = cfg.get("ckpt_path")
        checkpoint_callback = getattr(trainer, "checkpoint_callback", None)
        checkpoint_dir = getattr(checkpoint_callback, "dirpath", None)
        auto_resume_path = os.path.join(checkpoint_dir, "last.ckpt") if checkpoint_dir else None
        if (
            ckpt_path is None
            and cfg.get("auto_resume", True)
            and auto_resume_path is not None
            and os.path.isfile(auto_resume_path)
        ):
            log.info(f"Auto-resuming from {auto_resume_path}")
            ckpt_path = auto_resume_path
        log.info("Starting training!")
        try:
            trainer.fit(model=model, datamodule=datamodule, ckpt_path=ckpt_path, weights_only=False)
        except ValueError as exc:
            if ckpt_path and "parameter group that doesn't match the size of optimizer's group" in str(exc):
                raise ValueError(
                    "Failed to restore optimizer state from checkpoint because the current trainable "
                    "parameter groups do not match the checkpoint. This usually means the model's "
                    "freeze settings or code changed after the checkpoint was saved. If you want exact "
                    "resume, restore the previous trainable parameter layout. If you want weights-only "
                    "initialization, set ckpt_path=null and disable auto_resume for this run."
                ) from exc
            raise

    train_metrics = trainer.callback_metrics

    if cfg.get("test"):
        log.info("Starting testing!")
        checkpoint_callback = getattr(trainer, "checkpoint_callback", None)
        ckpt_path = getattr(checkpoint_callback, "best_model_path", None)
        if not ckpt_path:
            log.warning("Best ckpt not found! Using current weights for testing...")
            ckpt_path = None
        trainer.test(model=model, datamodule=datamodule, ckpt_path=ckpt_path)
        log.info(f"Best ckpt path: {ckpt_path}")

    test_metrics = trainer.callback_metrics

    # merge train and test metrics
    metric_dict = {**train_metrics, **test_metrics}

    return metric_dict, object_dict


@hydra.main(version_base="1.3", config_path="configs", config_name="train.yaml")
def main(cfg: DictConfig) -> Optional[float]:
    """Main entry point for training.

    :param cfg: DictConfig configuration composed by Hydra.
    :return: Optional[float] with optimized metric value.
    """
    # apply extra utilities
    # (e.g. ask for tags if none are provided in cfg, print cfg tree, etc.)
    extras(cfg)

    # train the model
    metric_dict, _ = train(cfg)

    # safely retrieve metric value for hydra-based hyperparameter optimization
    metric_value = get_metric_value(metric_dict=metric_dict, metric_name=cfg.get("optimized_metric"))

    # return optimized metric
    return metric_value


if __name__ == "__main__":
    main()
