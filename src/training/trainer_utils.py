# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""
Utility functions for the HuggingFace Trainer integration.

Provides safe model saving for DeepSpeed-sharded models and helper
functions for training configuration.
"""

import transformers


def safe_save_model_for_hf_trainer(
    trainer: transformers.Trainer,
    output_dir: str,
) -> None:
    """Collect the model state dict and save to disk.

    When using DeepSpeed ZeRO Stage 3, model parameters are sharded across
    GPUs. This function collects the full state dict, moves it to CPU,
    and saves it through the trainer's built-in save mechanism.

    Args:
        trainer: The HuggingFace Trainer instance.
        output_dir: Directory to save the model checkpoint.
    """
    state_dict = trainer.model.state_dict()
    if trainer.args.should_save:
        cpu_state_dict = {
            key: value.cpu() for key, value in state_dict.items()
        }
        del state_dict
        trainer._save(output_dir, state_dict=cpu_state_dict)  # noqa


def rank0_print(local_rank: int, *args) -> None:
    """Print only on the main process (rank 0).

    Args:
        local_rank: The local process rank.
        *args: Arguments to pass to print().
    """
    if local_rank == 0:
        print(*args)
