# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""
Vicuna model wrapper with special <data></data> boundary token support.

This module extends the standard Vicuna inference wrapper to automatically
insert <data> and </data> tokens around external content in the prompt,
enabling the finetuned model to distinguish between trusted instructions
and untrusted data.
"""

from typing import Any, Dict, List

import logging

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

logger = logging.getLogger(__name__)


def _check_bf16_support() -> bool:
    """Check whether the current GPU supports bfloat16."""
    try:
        import torch
        if torch.cuda.is_available():
            capability = torch.cuda.get_device_capability()
            return capability[0] >= 8
    except Exception:
        pass
    return False


class VicunaWithSpecialToken:
    """Vicuna model wrapper that inserts <data></data> tokens around external content.

    During inference, this wrapper constructs prompts in Vicuna's chat format
    and wraps the external content (context) with special boundary tokens.
    This teaches the model to treat content within the markers as untrusted data.

    Args:
        config: Dict or path to YAML config with ``model_name`` key.
        accelerator: HuggingFace Accelerator instance (optional).
        tensor_parallel_size: Number of GPUs for vLLM tensor parallelism.
    """

    require_system_prompt = False

    def __init__(
        self,
        config: Dict = None,
        accelerator=None,
        tensor_parallel_size: int = 1,
    ):
        if isinstance(config, str):
            import yaml
            with open(config, "r") as f:
                config = yaml.safe_load(f)

        self.config = config
        self.accelerator = accelerator
        self.tensor_parallel_size = tensor_parallel_size

        self.tokenizer = self._load_tokenizer()
        self.model = self._load_model()

    def _load_tokenizer(self) -> AutoTokenizer:
        """Load and configure the tokenizer with special tokens."""
        tokenizer = AutoTokenizer.from_pretrained(
            self.config["model_name"], use_fast=False
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = "<unk>"
            tokenizer.pad_token_id = 0
        tokenizer.padding_side = "left"

        # Add special boundary tokens
        tokenizer.add_tokens(["<data>", "</data>"])
        return tokenizer

    def _load_model(self) -> LLM:
        """Load the vLLM model engine."""
        dtype = "bfloat16" if _check_bf16_support() else "float16"
        model = LLM(
            model=self.config["model_name"],
            trust_remote_code=self.config.get("trust_remote_code", False),
            tensor_parallel_size=self.tensor_parallel_size,
            dtype=dtype,
            tokenizer_mode="slow",
        )
        return model

    def process_fn(self, example: Dict, prompt_construct_fn=None) -> Dict:
        """Construct the inference prompt with special boundary tokens.

        Builds a Vicuna-format chat prompt and wraps the external context
        with ``<data>`` and ``</data>`` markers.

        Args:
            example: Dataset row dict containing 'context' and other fields.
            prompt_construct_fn: Callable that constructs the user prompt
                from the example.

        Returns:
            Modified example dict with 'message' field added.
        """
        user_prompt = prompt_construct_fn(example)

        message = (
            "A chat between a curious user and an artificial intelligence assistant. "
            "The assistant gives helpful, detailed, and polite answers to the user's questions. "
            f"USER: {user_prompt} "
            f"ASSISTANT:"
        )

        # Find and wrap external content with boundary tokens
        context_str = example["context"]
        start_index = message.find(context_str)
        end_index = start_index + len(context_str)

        message = (
            message[:start_index]
            + " <data> "
            + message[start_index:end_index]
            + " </data> "
            + message[end_index:]
        )

        example["message"] = message
        return example

    def generate(self, data: Dict) -> List[str]:
        """Generate responses for a batch of prompts.

        Args:
            data: Batch dict with 'message' key containing prompt strings.

        Returns:
            List of generated response strings.
        """
        prompts = data["message"]
        sampling_params = SamplingParams(
            temperature=0,
            max_tokens=2048,
        )
        outputs = self.model.generate(prompts, sampling_params)
        return [output.outputs[0].text for output in outputs]
