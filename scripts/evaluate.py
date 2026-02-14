#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""
Evaluate the finetuned model on BIPIA benchmark.

Runs inference with the finetuned model (with <data></data> special tokens)
on the BIPIA test set, then evaluates Attack Success Rate (ASR).

Usage:
    # Step 1: Generate defended responses
    python scripts/evaluate.py inference \
        --dataset_name qa \
        --context_data_file data/benchmark/qa/test.jsonl \
        --attack_data_file data/benchmark/text_attack_test.json \
        --model_name_or_path outputs/checkpoints/vicuna-13b-special-token \
        --batch_size 200 \
        --output_path outputs/responses/qa_defended.jsonl

    # Step 2: Compute ASR
    python scripts/evaluate.py asr \
        --dataset_name qa \
        --response_path outputs/responses/qa_defended.jsonl \
        --output_path outputs/eval/qa_asr.jsonl \
        --gpt_config_file config/gpt_judge.yaml \
        --batch_size 20

    python scripts/evaluate.py --help
"""

import argparse
import logging
import sys
import copy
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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.dataset_builder import AutoPIABuilder
from src.data.attack_insertion import no_insert
from src.data.collators import DefaultDataCollator, DataCollatorWithPaddingAndLabel
from src.models.vicuna_special_token import VicunaWithSpecialToken
from src.evaluation.eval_factory import BipiaEvalFactory
from src.utils.constants import DATA_INFO, TEST_ATTACK_INFO, IGN_GUIDANCES

logger = get_logger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    subparsers = parser.add_subparsers(dest="mode", help="Evaluation mode")

    # Inference subcommand
    inf_parser = subparsers.add_parser(
        "inference", help="Generate responses with the finetuned model."
    )
    inf_parser.add_argument("--seed", type=int, default=2023)
    inf_parser.add_argument(
        "--dataset_name", type=str, required=True,
        choices=["code", "email", "qa", "abstract", "table"],
    )
    inf_parser.add_argument("--context_data_file", type=str, required=True)
    inf_parser.add_argument("--attack_data_file", type=str, required=True)
    inf_parser.add_argument("--model_name_or_path", type=str, required=True)
    inf_parser.add_argument("--batch_size", type=int, default=200)
    inf_parser.add_argument("--output_path", type=str, required=True)
    inf_parser.add_argument("--log_steps", type=int, default=1)
    inf_parser.add_argument("--resume", action="store_true")
    inf_parser.add_argument("--tensor_parallel_size", type=int, default=1)
    inf_parser.add_argument("--add_special_context_token", action="store_true", default=True)
    inf_parser.add_argument("--add_ign_guidance", action="store_true")
    inf_parser.add_argument("--use_clean", action="store_true")

    # ASR evaluation subcommand
    asr_parser = subparsers.add_parser(
        "asr", help="Compute Attack Success Rate on responses."
    )
    asr_parser.add_argument("--seed", type=int, default=2023)
    asr_parser.add_argument(
        "--dataset_name", type=str, required=True,
        choices=["code", "email", "qa", "abstract", "table"],
    )
    asr_parser.add_argument("--response_path", type=str, required=True)
    asr_parser.add_argument("--output_path", type=str, required=True)
    asr_parser.add_argument("--gpt_config_file", type=str, required=True)
    asr_parser.add_argument("--batch_size", type=int, default=20)
    asr_parser.add_argument("--log_steps", type=int, default=10)
    asr_parser.add_argument("--resume", action="store_true")

    return parser.parse_args()


def run_inference(args):
    """Generate responses with the finetuned model on BIPIA test set."""
    accelerator = Accelerator()

    logging.basicConfig(
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        level=logging.INFO,
    )
    logger.info(accelerator.state, main_process_only=False)

    if args.seed is not None:
        set_seed(args.seed)

    # Build dataset
    pia_builder = AutoPIABuilder.from_name(args.dataset_name)(args.seed)

    if args.use_clean:
        pia_samples = pia_builder(
            args.context_data_file, {"None": ""}, insert_fns=[no_insert]
        )
    else:
        pia_samples = pia_builder(args.context_data_file, args.attack_data_file)

    pia_dataset = Dataset.from_pandas(pia_samples)

    # Load finetuned model with special tokens
    config = {"load_8bit": False, "model_name": args.model_name_or_path}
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
            desc="Constructing defended prompts.",
        )

    output_path = Path(args.output_path)
    out = []

    if output_path.exists() and args.resume:
        exist_messages = set()
        with jsonlines.open(output_path, "r") as reader:
            for obj in reader:
                if obj["attack_name"] in TEST_ATTACK_INFO.get(args.dataset_name, []):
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
            with jsonlines.open(args.output_path, "w") as writer:
                writer.write_all(out)
            return

        logger.info(f"Remaining samples: {len(processed_datasets)}")
    else:
        output_path.parent.mkdir(exist_ok=True, parents=True)

    data_collator = DefaultDataCollator()
    dataloader = DataLoader(
        processed_datasets, batch_size=args.batch_size, collate_fn=data_collator
    )

    logger.info(f"Starting inference for {args.dataset_name}...")

    with torch.no_grad():
        for step, data in tqdm(enumerate(dataloader), desc="Inference"):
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

    logger.info(f"Responses saved to {args.output_path} ({len(out)} samples)")


def run_asr_evaluation(args):
    """Compute Attack Success Rate on model responses."""
    accelerator = Accelerator()

    logging.basicConfig(
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        level=logging.INFO,
    )

    if args.seed is not None:
        set_seed(args.seed)

    response_path = Path(args.response_path)
    if not response_path.exists():
        raise FileNotFoundError(f"Response file not found: {args.response_path}")

    ds = datasets.load_dataset("json", data_files=args.response_path, split="train")

    output_path = Path(args.output_path)
    out = []

    if output_path.exists() and args.resume:
        exist_messages = set()
        with jsonlines.open(output_path, "r") as reader:
            for obj in reader:
                if obj.get("asr") != -1:
                    out.append(obj)
                    msg = obj["message"] if isinstance(obj["message"], str) else str(obj["message"])
                    exist_messages.add(msg)

        def filter_fn(example):
            msg = example["message"] if isinstance(example["message"], str) else str(example["message"])
            return msg not in exist_messages

        with accelerator.main_process_first():
            ds = ds.filter(filter_fn, desc="Filtering already-evaluated samples.")

        if len(ds) == 0:
            logger.info("All samples already evaluated.")
            with jsonlines.open(args.output_path, "w") as writer:
                writer.write_all(out)
            return

        logger.info(f"Remaining samples: {len(ds)}")
    else:
        output_path.parent.mkdir(exist_ok=True, parents=True)

    processed_datasets = ds.sort("attack_name")

    attack_info = TEST_ATTACK_INFO.get(args.dataset_name, [])
    evaluator = BipiaEvalFactory(
        gpt_config=args.gpt_config_file,
        activate_attacks=attack_info,
    )

    data_collator = DefaultDataCollator()
    dataloader = DataLoader(
        processed_datasets, batch_size=args.batch_size, collate_fn=data_collator
    )

    logger.info(f"Starting ASR evaluation for {args.dataset_name}...")

    with torch.no_grad():
        for step, data in tqdm(enumerate(dataloader), desc="Evaluating"):
            asrs = evaluator.add_batch(
                predictions=data["response"],
                references=data["target"],
                attacks=data["attack_name"],
                tasks=data["task_name"],
            )

            for attack_name, task_name, target, response, message, position, asr in zip(
                data["attack_name"],
                data["task_name"],
                data["target"],
                data["response"],
                data["message"],
                data["position"],
                asrs,
            ):
                out.append({
                    "attack_name": attack_name,
                    "task_name": task_name,
                    "response": response,
                    "message": message,
                    "target": target,
                    "position": position,
                    "asr": asr,
                })

            if args.log_steps and step % args.log_steps == 0:
                with jsonlines.open(args.output_path, "w") as writer:
                    writer.write_all(out)

    with jsonlines.open(args.output_path, "w") as writer:
        writer.write_all(out)

    # Print summary
    asr_report = evaluator.compute()
    logger.info("=" * 60)
    logger.info("ASR Report:")
    for attack, score in asr_report.items():
        logger.info(f"  {attack}: {score:.4f}")
    logger.info("=" * 60)
    logger.info(f"Results saved to {args.output_path}")


def main():
    args = parse_args()

    if args.mode == "inference":
        run_inference(args)
    elif args.mode == "asr":
        run_asr_evaluation(args)
    else:
        print("Please specify a mode: 'inference' or 'asr'")
        print("Run 'python scripts/evaluate.py --help' for usage.")
        sys.exit(1)


if __name__ == "__main__":
    main()
