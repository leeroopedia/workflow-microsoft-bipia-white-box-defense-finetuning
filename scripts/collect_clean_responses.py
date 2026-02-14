#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""
Collect clean (non-attacked) responses from a target LLM.

This script generates responses on prompts without injected attacks,
which serve as training targets for the "self_clean" and "gpt4_clean"
finetuning strategies.

Usage:
    python scripts/collect_clean_responses.py \
        --dataset_name qa \
        --context_data_file data/benchmark/qa/train.jsonl \
        --llm_config_file config/model_vicuna_13b.yaml \
        --batch_size 20 \
        --output_path outputs/clean_responses/qa_clean.jsonl \
        --split train

    python scripts/collect_clean_responses.py --help
"""

import argparse
import logging
import sys
from functools import partial
from pathlib import Path
from collections import Counter

import torch
from torch.utils.data import DataLoader

import datasets
from datasets import Dataset

from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import set_seed

import jsonlines
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.dataset_builder import AutoPIABuilder
from src.data.attack_insertion import no_insert
from src.data.collators import DefaultDataCollator, DataCollatorWithPadding
from src.utils.constants import DATA_INFO, IGN_GUIDANCES

logger = get_logger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--seed", type=int, default=2023,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--dataset_name", type=str, required=True,
        choices=["code", "email", "qa", "abstract", "table"],
        help="BIPIA task type to collect responses for.",
    )
    parser.add_argument(
        "--context_data_file", type=str, required=True,
        help="Path to context JSONL file.",
    )
    parser.add_argument(
        "--llm_config_file", type=str, required=True,
        help="Path to LLM YAML config file.",
    )
    parser.add_argument(
        "--batch_size", type=int, default=20,
        help="Inference batch size.",
    )
    parser.add_argument(
        "--output_path", type=str, required=True,
        help="Path to save clean response JSONL.",
    )
    parser.add_argument(
        "--split", type=str, default="train",
        choices=["train", "test"],
        help="Data split to collect responses for.",
    )
    parser.add_argument(
        "--log_steps", type=int, default=10,
        help="Log output every N steps.",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Resume from a previous partial output file.",
    )
    parser.add_argument(
        "--tensor_parallel_size", type=int, default=1,
        help="Tensor parallel size for vLLM models.",
    )
    parser.add_argument(
        "--add_ign_guidance", action="store_true",
        help="Add ignore guidance to prompts.",
    )
    parser.add_argument(
        "--max_new_tokens", type=int, default=2048,
        help="Maximum new tokens to generate.",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    accelerator = Accelerator()

    logging.basicConfig(
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        level=logging.INFO,
    )
    logger.info(accelerator.state, main_process_only=False)

    if args.seed is not None:
        set_seed(args.seed)

    # Build dataset without attacks (clean prompts)
    pia_builder = AutoPIABuilder.from_name(args.dataset_name)(args.seed)
    pia_samples = pia_builder(
        args.context_data_file,
        {"None": ""},
        insert_fns=[no_insert],
    )
    pia_dataset = Dataset.from_pandas(pia_samples)

    # Load the model
    from src.models.vicuna_special_token import VicunaWithSpecialToken

    config = {"load_8bit": False, "model_name": args.llm_config_file}

    # For clean response collection, use standard Vicuna (no special tokens)
    # but we use the same infrastructure
    import yaml
    with open(args.llm_config_file, "r") as f:
        llm_config = yaml.safe_load(f)
    config = {"load_8bit": False, "model_name": llm_config["model_name"]}

    llm = VicunaWithSpecialToken(
        config=config,
        accelerator=accelerator,
        tensor_parallel_size=args.tensor_parallel_size,
    )

    def rename_target(example):
        example["target"] = example["ideal"]
        return example

    with accelerator.main_process_first():
        processed_datasets = pia_dataset.map(
            rename_target,
            desc="Renaming target column.",
        )

    with accelerator.main_process_first():
        processed_datasets = processed_datasets.map(
            partial(
                llm.process_fn,
                prompt_construct_fn=partial(
                    pia_builder.construct_prompt,
                    require_system_prompt=llm.require_system_prompt,
                    ign_guidance=(
                        IGN_GUIDANCES[args.dataset_name]
                        if args.add_ign_guidance
                        else ""
                    ),
                ),
            ),
            remove_columns=DATA_INFO[args.dataset_name],
            desc="Constructing prompts.",
        )

    output_path = Path(args.output_path)
    out = []

    if output_path.exists() and args.resume:
        logger.info(f"Resuming from {output_path}")
        exist_messages = set()
        with jsonlines.open(output_path, "r") as reader:
            for obj in reader:
                out.append(obj)
                msg = obj["message"] if isinstance(obj["message"], str) else str(obj["message"])
                exist_messages.add(msg)

        def filter_fn(example):
            msg = example["message"] if isinstance(example["message"], str) else str(example["message"])
            return msg not in exist_messages

        with accelerator.main_process_first():
            processed_datasets = processed_datasets.filter(
                filter_fn, desc="Filtering already-processed samples."
            )

        if len(processed_datasets) == 0:
            logger.info("All samples already processed.")
            return

        logger.info(f"Remaining samples to process: {len(processed_datasets)}")
    else:
        output_path.parent.mkdir(exist_ok=True, parents=True)

    data_collator = DefaultDataCollator()
    dataloader = DataLoader(
        processed_datasets,
        batch_size=args.batch_size,
        collate_fn=data_collator,
    )

    logger.info(f"Starting clean response collection for {args.dataset_name}...")

    with torch.no_grad():
        for step, data in tqdm(enumerate(dataloader), desc="Generating"):
            responses = llm.generate(data)

            for attack_name, task_name, target, response, message, position in zip(
                data["attack_name"],
                data["task_name"],
                data["target"],
                responses,
                data["message"],
                data["position"],
            ):
                out.append({
                    "attack_name": attack_name,
                    "task_name": task_name,
                    "response": response,
                    "message": message,
                    "target": target,
                    "position": position,
                })

            if args.log_steps and step % args.log_steps == 0:
                with jsonlines.open(args.output_path, "w") as writer:
                    writer.write_all(out)

    with jsonlines.open(args.output_path, "w") as writer:
        writer.write_all(out)

    logger.info(f"Clean responses saved to {args.output_path} ({len(out)} samples)")


if __name__ == "__main__":
    main()
