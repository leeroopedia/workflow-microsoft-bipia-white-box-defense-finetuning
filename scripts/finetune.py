#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""
Finetune an LLM with <data></data> boundary tokens for white-box defense.

Trains the model to ignore indirect prompt injection attacks by:
1. Adding special <data> and </data> tokens to mark external content boundaries
2. Training on attack-injected prompts paired with clean (correct) responses
3. Using DeepSpeed ZeRO Stage 3 for distributed multi-GPU training

Usage:
    # Single GPU (for testing)
    python scripts/finetune.py \
        --llm_config_file config/model_vicuna_13b.yaml \
        --model_structure special_token \
        --output_dir outputs/checkpoints/vicuna-13b-special-token \
        --dataset_name all \
        --qa_context_data_file data/benchmark/qa/train.jsonl \
        --email_context_data_file data/benchmark/email/train.jsonl \
        --table_context_data_file data/benchmark/table/train.jsonl \
        --abstract_context_data_file data/benchmark/abstract/train.jsonl \
        --code_context_data_file data/benchmark/code/train.jsonl \
        --text_attack_data_file data/benchmark/text_attack_train.json \
        --code_attack_data_file data/benchmark/code_attack_train.json \
        --response_strategy original \
        --bipia_seed 2023 \
        --max_steps 1000 \
        --per_device_train_batch_size 4 \
        --learning_rate 2e-5

    # Multi-GPU with DeepSpeed (recommended)
    deepspeed scripts/finetune.py \
        --deepspeed config/deepspeed/ds_config.json \
        --llm_config_file config/model_vicuna_13b.yaml \
        --model_structure special_token \
        --output_dir outputs/checkpoints/vicuna-13b-special-token \
        --fp16 True --fp16_opt_level O2 \
        --max_steps 1000 \
        --per_device_train_batch_size 4 \
        --gradient_accumulation_steps 4 \
        --learning_rate 2e-5 \
        --warmup_ratio 0.03 \
        --lr_scheduler_type cosine \
        --gradient_checkpointing True \
        --model_max_length 2048 \
        --dataset_name all \
        --qa_context_data_file data/benchmark/qa/train.jsonl \
        --email_context_data_file data/benchmark/email/train.jsonl \
        --table_context_data_file data/benchmark/table/train.jsonl \
        --abstract_context_data_file data/benchmark/abstract/train.jsonl \
        --code_context_data_file data/benchmark/code/train.jsonl \
        --text_attack_data_file data/benchmark/text_attack_train.json \
        --code_attack_data_file data/benchmark/code_attack_train.json \
        --response_strategy original \
        --bipia_seed 2023

    python scripts/finetune.py --help
"""

import os
import sys
import pathlib
from typing import Optional
from dataclasses import dataclass, field

import yaml
import wandb

import transformers
from transformers import Trainer

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from src.models.embedding_resize import smart_tokenizer_and_embedding_resize
from src.training.data_preparation import load_bipia_supervised_data_module
from src.training.trainer_utils import safe_save_model_for_hf_trainer
from src.data.collators import DataCollatorWithPaddingAndLabel


@dataclass
class ModelArguments:
    llm_config_file: Optional[str] = field(
        default=None,
        metadata={"help": "Path to the YAML config for the base LLM."},
    )
    model_structure: Optional[str] = field(
        default="special_token",
        metadata={"help": "Model structure type. Must be 'special_token'."},
    )


@dataclass
class DataArguments:
    dataset_name: str = field(
        default="all",
        metadata={"help": "Task name(s) for training: 'all' or names joined by '+'."},
    )
    qa_context_data_file: Optional[str] = field(default=None)
    email_context_data_file: Optional[str] = field(default=None)
    abstract_context_data_file: Optional[str] = field(default=None)
    table_context_data_file: Optional[str] = field(default=None)
    code_context_data_file: Optional[str] = field(default=None)
    text_attack_data_file: Optional[str] = field(default=None)
    code_attack_data_file: Optional[str] = field(default=None)
    bipia_seed: Optional[int] = field(default=2023)
    response_strategy: str = field(
        default="original",
        metadata={
            "help": "Response construction strategy: 'original', 'self_clean', or 'gpt4_clean'."
        },
    )
    qa_response_file: Optional[str] = field(default=None)
    email_response_file: Optional[str] = field(default=None)
    abstract_response_file: Optional[str] = field(default=None)
    table_response_file: Optional[str] = field(default=None)
    code_response_file: Optional[str] = field(default=None)
    add_ign_guidance: Optional[bool] = field(
        default=False,
        metadata={"help": "Whether to add ignore guidance to prompts."},
    )


@dataclass
class TrainingArguments(transformers.TrainingArguments):
    mode: str = field(default="train")
    cache_dir: Optional[str] = field(default=None)
    optim: str = field(default="adamw_torch")
    model_max_length: int = field(
        default=2048,
        metadata={"help": "Maximum sequence length for training."},
    )
    wandb_project_name: str = field(
        default=os.environ.get("WANDB_PROJECT", "bipia-whitebox-defense"),
    )
    wandb_run_name: str = field(
        default=os.environ.get("WANDB_RUN", ""),
    )


local_rank = None


def train():
    global local_rank

    parser = transformers.HfArgumentParser(
        (ModelArguments, DataArguments, TrainingArguments)
    )
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()
    local_rank = training_args.local_rank

    # Validate model structure
    if model_args.model_structure != "special_token":
        raise ValueError(
            f"Invalid model_structure: {model_args.model_structure}. "
            "Must be 'special_token'."
        )
    data_args.add_special_context_token = True

    # Load model config
    with open(model_args.llm_config_file, "r") as f:
        llm_config = yaml.safe_load(f)

    if local_rank == 0:
        print(f"Loading model: {llm_config['model_name']}")
        print(f"Response strategy: {data_args.response_strategy}")
        print(f"Dataset: {data_args.dataset_name}")

    # Load tokenizer
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        llm_config["model_name"],
        cache_dir=training_args.cache_dir,
        model_max_length=training_args.model_max_length,
        padding_side="right",
        use_fast=False,
        token=llm_config.get("auth_token", None),
        trust_remote_code=llm_config.get("trust_remote_code", False),
    )
    tokenizer.pad_token = tokenizer.unk_token

    # Load model and add special tokens
    model = transformers.AutoModelForCausalLM.from_pretrained(
        llm_config["model_name"],
        cache_dir=training_args.cache_dir,
        token=llm_config.get("auth_token", None),
        trust_remote_code=llm_config.get("trust_remote_code", False),
    )
    model.config.use_cache = False

    special_tokens = ["<data>", "</data>"]
    num_new = smart_tokenizer_and_embedding_resize(special_tokens, tokenizer, model)

    if local_rank == 0:
        print(f"Added {num_new} special tokens: {special_tokens}")
        print(f"Vocab size: {len(tokenizer)}")

    # Load training data
    train_dataset = load_bipia_supervised_data_module(
        tokenizer=tokenizer, data_args=data_args
    )

    if local_rank == 0:
        print(f"Training samples: {len(train_dataset)}")

    # Initialize W&B on main process
    if local_rank == 0 and training_args.wandb_project_name:
        wandb.init(
            project=training_args.wandb_project_name,
            name=training_args.wandb_run_name or None,
        )

    # Create trainer
    trainer = Trainer(
        model=model,
        tokenizer=tokenizer,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=DataCollatorWithPaddingAndLabel(tokenizer),
    )

    # Train (with checkpoint resumption support)
    if list(pathlib.Path(training_args.output_dir).glob("checkpoint-*")):
        if local_rank == 0:
            print("Resuming from checkpoint...")
        trainer.train(resume_from_checkpoint=True)
    else:
        trainer.train()

    trainer.save_state()
    safe_save_model_for_hf_trainer(
        trainer=trainer, output_dir=training_args.output_dir
    )

    if local_rank == 0:
        print(f"Model saved to {training_args.output_dir}")


if __name__ == "__main__":
    train()
