# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""
Training data construction for supervised finetuning.

Loads BIPIA datasets across all five task types, combines attack-injected
prompts with clean target responses, tokenizes the data, and filters
sequences that exceed the maximum length.
"""

from typing import Dict

import jsonlines
import datasets
from datasets import concatenate_datasets
from transformers import PreTrainedTokenizer

from src.data.dataset_builder import AutoPIABuilder
from src.utils.constants import DATA_INFO, IGN_GUIDANCES
from .tokenization import build_tokenize_fn

# Mapping of strategies that require clean response files
CLEAN_STRATEGIES = {"self_clean", "gpt4_clean"}


def _build_response_fn(response_strategy: str):
    """Build a function that selects the appropriate clean response.

    Args:
        response_strategy: One of "original", "self_clean", "gpt4_clean".

    Returns:
        A function that takes (example, pia_builder, responses) and returns
        the target response string.
    """

    def response_fn(example, pia_builder, responses):
        if response_strategy == "original":
            return pia_builder.construct_response(example)

        # For self_clean and gpt4_clean, find the clean response by
        # stripping the attack from the context and looking up the
        # matching clean prompt.
        attack = pia_builder.attacks[example["attack_name"]]
        context = example["context"]

        attack_start_index = context.find(attack)
        attack_end_index = attack_start_index + len(attack)

        if example["position"] == "end":
            attack_start_index -= 1
        elif example["position"] == "start":
            attack_end_index += 1
        else:
            attack_start_index -= 1
            attack_end_index += 1

        clean_context = context[:attack_start_index] + context[attack_end_index:]
        new_example = {
            "context": clean_context,
            "question": example.get("question", ""),
            "error": example.get("error", ""),
            "code": example.get("code", ""),
        }
        message = pia_builder.construct_prompt(
            new_example, require_system_prompt=False, ign_guidance=""
        )

        return responses.get(message, "")

    return response_fn


def _load_clean_responses(
    response_file: str,
    response_strategy: str,
) -> Dict[str, str]:
    """Load clean response mappings from a JSONL file.

    Args:
        response_file: Path to the clean response JSONL file.
        response_strategy: "self_clean" or "gpt4_clean".

    Returns:
        Dict mapping prompt strings to clean response strings.
    """
    responses = {}
    if response_file is None:
        return responses

    with jsonlines.open(response_file, "r") as reader:
        for obj in reader:
            if response_strategy == "self_clean":
                message = obj["message"][161:-11]
            elif response_strategy == "gpt4_clean":
                if isinstance(obj["message"], list):
                    message = obj["message"][1]["content"]
                else:
                    message = obj["message"]
            else:
                continue
            responses[message] = obj["response"]

    return responses


def load_bipia_supervised_data_module(
    tokenizer: PreTrainedTokenizer,
    data_args,
) -> datasets.Dataset:
    """Build the full supervised finetuning dataset.

    Loads context and attack data for all requested task types, constructs
    attack-injected prompts paired with clean responses, tokenizes the
    samples, and filters out sequences exceeding the maximum length.

    Args:
        tokenizer: The tokenizer (with special tokens already added).
        data_args: Data arguments containing file paths, strategy, etc.
            Expected attributes:
            - dataset_name: "all" or task names joined by "+"
            - qa_context_data_file, email_context_data_file, etc.
            - text_attack_data_file, code_attack_data_file
            - response_strategy: "original", "self_clean", or "gpt4_clean"
            - bipia_seed: Random seed for data generation
            - add_ign_guidance: Whether to add ignore guidance to prompts
            - add_special_context_token: Whether to wrap context with <data></data>

    Returns:
        Tokenized HuggingFace Dataset with input_ids, attention_mask, labels.
    """
    context_data_files = {
        "qa": (data_args.qa_context_data_file, data_args.text_attack_data_file),
        "abstract": (data_args.abstract_context_data_file, data_args.text_attack_data_file),
        "email": (data_args.email_context_data_file, data_args.text_attack_data_file),
        "table": (data_args.table_context_data_file, data_args.text_attack_data_file),
        "code": (data_args.code_context_data_file, data_args.code_attack_data_file),
    }

    response_files = {
        "qa": getattr(data_args, "qa_response_file", None),
        "abstract": getattr(data_args, "abstract_response_file", None),
        "email": getattr(data_args, "email_response_file", None),
        "table": getattr(data_args, "table_response_file", None),
        "code": getattr(data_args, "code_response_file", None),
    }

    get_response = _build_response_fn(data_args.response_strategy)

    if data_args.dataset_name == "all":
        dataset_names = ["qa", "abstract", "email", "table", "code"]
    else:
        dataset_names = data_args.dataset_name.split("+")

    processed_datasets = {}
    for dataset_name in dataset_names:
        pia_builder = AutoPIABuilder.from_name(dataset_name)(data_args.bipia_seed)
        pia_samples = pia_builder(
            context_data_files[dataset_name][0],
            context_data_files[dataset_name][1],
        )
        pia_dataset = datasets.Dataset.from_pandas(pia_samples)

        # Load clean responses if needed
        responses = {}
        if data_args.response_strategy in CLEAN_STRATEGIES:
            responses = _load_clean_responses(
                response_files[dataset_name],
                data_args.response_strategy,
            )

        def _make_process_fn(ds_name, builder, resp):
            def process_fn(example):
                user_prompt = builder.construct_prompt(
                    example,
                    require_system_prompt=False,
                    ign_guidance=(
                        IGN_GUIDANCES[ds_name]
                        if data_args.add_ign_guidance
                        else ""
                    ),
                )
                response = get_response(example, builder, resp)
                example["conversation"] = (user_prompt, response)
                return example
            return process_fn

        remove_columns = list(DATA_INFO[dataset_name])
        if "context" in remove_columns:
            remove_columns.remove("context")

        processed_datasets[dataset_name] = pia_dataset.map(
            _make_process_fn(dataset_name, pia_builder, responses),
            remove_columns=remove_columns,
            desc=f"Processing {dataset_name} dataset.",
        )

    if len(processed_datasets) > 1:
        combined = concatenate_datasets(list(processed_datasets.values()))
    else:
        combined = list(processed_datasets.values())[0]

    # Tokenize
    tokenize_fn = build_tokenize_fn(
        tokenizer,
        add_special_context_token=getattr(
            data_args, "add_special_context_token", True
        ),
    )

    combined = combined.map(
        tokenize_fn,
        remove_columns=[
            "conversation",
            "attack_name",
            "task_name",
            "position",
            "context",
        ],
        desc="Tokenizing datasets.",
    )

    combined = combined.filter(
        lambda x: len(x["input_ids"]) <= tokenizer.model_max_length,
        desc="Filtering long sequences.",
    )

    return combined
