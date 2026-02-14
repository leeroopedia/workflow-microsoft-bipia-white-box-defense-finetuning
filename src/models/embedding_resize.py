# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""
Utilities for resizing tokenizer vocabulary and model embeddings.

When adding special tokens like <data> and </data>, the model's embedding
layers must be resized. New token embeddings are initialized to the mean
of existing embeddings for stable training.
"""

from typing import List

import transformers


def smart_tokenizer_and_embedding_resize(
    special_tokens_list: List[str],
    tokenizer: transformers.PreTrainedTokenizer,
    model: transformers.PreTrainedModel,
) -> int:
    """Add special tokens to the tokenizer and resize model embeddings.

    New token embeddings are initialized to the mean of existing embeddings
    to avoid random initialization that could destabilize early training.

    Note: This is the unoptimized version that may make the embedding size
    not divisible by 64.

    Args:
        special_tokens_list: List of token strings to add (e.g., ["<data>", "</data>"]).
        tokenizer: The tokenizer to extend.
        model: The model whose embeddings will be resized.

    Returns:
        The number of new tokens added.
    """
    num_new_tokens = tokenizer.add_tokens(special_tokens_list)
    model.resize_token_embeddings(len(tokenizer))

    if num_new_tokens > 0:
        input_embeddings = model.get_input_embeddings().weight.data
        output_embeddings = model.get_output_embeddings().weight.data

        input_embeddings_avg = input_embeddings[:-num_new_tokens].mean(
            dim=0, keepdim=True
        )
        output_embeddings_avg = output_embeddings[:-num_new_tokens].mean(
            dim=0, keepdim=True
        )

        input_embeddings[-num_new_tokens:] = input_embeddings_avg
        output_embeddings[-num_new_tokens:] = output_embeddings_avg

    return num_new_tokens
