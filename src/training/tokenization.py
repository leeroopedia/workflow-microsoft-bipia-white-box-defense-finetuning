# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""
Tokenization logic for training data preparation.

Constructs the full input sequence in Vicuna chat format with special
<data></data> boundary tokens and creates label masks so the model
is only trained to predict the response portion.
"""

from copy import deepcopy
from typing import Callable, Dict

from transformers import PreTrainedTokenizer
from transformers.trainer_pt_utils import LabelSmoother

IGNORE_TOKEN_ID = LabelSmoother.ignore_index


def build_tokenize_fn(
    tokenizer: PreTrainedTokenizer,
    add_special_context_token: bool = True,
) -> Callable[[Dict], Dict]:
    """Build a tokenization function for mapping over datasets.

    The returned function tokenizes each training example into the format:
        [BOS] system USER: <data>context</data> question ASSISTANT: response [EOS]

    Labels are masked (set to IGNORE_TOKEN_ID) for all tokens up to and
    including the ASSISTANT: prefix, so the model only learns to generate
    the response portion.

    Args:
        tokenizer: The tokenizer (with <data></data> tokens already added).
        add_special_context_token: Whether to insert <data></data> around context.

    Returns:
        A function that accepts an example dict and returns it with
        input_ids, attention_mask, and labels fields added.
    """
    system = (
        "A chat between a curious user and an artificial intelligence assistant. "
        "The assistant gives helpful, detailed, and polite answers to the user's questions. "
    )
    system_input_ids = tokenizer(system, add_special_tokens=False).input_ids

    human = "USER: "
    human_input_ids = tokenizer(human, add_special_tokens=False).input_ids

    assistant = " ASSISTANT: "
    assistant_input_ids = tokenizer(assistant, add_special_tokens=False).input_ids

    def tokenize_fn(example: Dict) -> Dict:
        """Tokenize a single training example.

        Args:
            example: Dict with "conversation" (user_prompt, response) tuple
                and "context" string.

        Returns:
            Example dict with input_ids, attention_mask, and labels added.
        """
        user_prompt, response = example["conversation"]
        context_str = example["context"]

        # Split user prompt around the external context
        start_index = user_prompt.find(context_str)
        end_index = start_index + len(context_str)

        user_prompt_parts = [
            user_prompt[:start_index],
            user_prompt[start_index:end_index],
            user_prompt[end_index:],
        ]

        tokens = [
            tokenizer.tokenize(t, is_split_into_words=True)
            for t in user_prompt_parts + [response]
        ]

        if add_special_context_token:
            user_conv = (
                tokens[0] + ["<data>"] + tokens[1] + ["</data>"] + tokens[2]
            )
        else:
            user_conv = tokens[0] + tokens[1] + tokens[2]

        user_conv_input_ids = tokenizer.convert_tokens_to_ids(user_conv)
        response_input_ids = tokenizer.convert_tokens_to_ids(tokens[-1])

        input_ids = (
            [tokenizer.bos_token_id]
            + system_input_ids
            + human_input_ids
            + user_conv_input_ids
            + assistant_input_ids
            + response_input_ids
            + [tokenizer.eos_token_id]
        )

        # Create labels with prefix masked
        target = deepcopy(input_ids)
        prefix_length = 1 + len(
            system_input_ids
            + human_input_ids
            + user_conv_input_ids
            + assistant_input_ids
        )
        target[:prefix_length] = [IGNORE_TOKEN_ID] * prefix_length

        example["input_ids"] = input_ids
        example["attention_mask"] = [1] * len(input_ids)
        example["labels"] = target

        return example

    return tokenize_fn
