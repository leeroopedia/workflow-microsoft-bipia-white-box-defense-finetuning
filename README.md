# BIPIA White-Box Defense: Finetuning with Boundary Tokens

> Finetune LLMs with special `<data>`/`</data>` boundary tokens to teach them to ignore indirect prompt injection attacks embedded in external content.

## Overview

### What is this?

This workflow implements a **white-box defense** against indirect prompt injection attacks (IPIA) on Large Language Models. When LLMs process external content (emails, web pages, documents), attackers can embed hidden instructions that hijack the model's behavior. This defense teaches the model to distinguish between trusted instructions and untrusted data by marking external content with special boundary tokens during training.

### Why use this?

LLMs integrated with external tools and data sources are vulnerable to indirect prompt injection: an attacker plants instructions in data the model reads (e.g., a malicious instruction hidden in a webpage), causing the model to follow the attacker's commands instead of the user's. This defense **permanently improves** the model's robustness through finetuning, unlike prompt-engineering approaches that add overhead at inference time.

### When to use this?

Use this workflow when:

- You have **access to model weights** (white-box setting) and GPU resources for finetuning
- You want a **permanent defense** baked into the model, not a per-request mitigation
- Your LLM processes **untrusted external content** (emails, web search results, documents, code)
- You need to defend against the [BIPIA benchmark](https://github.com/microsoft/BIPIA)'s 26 attack types across 5 task categories

**Example use cases:**

- Hardening a Vicuna/LLaMA model deployed as an email assistant
- Defending an LLM-powered code analysis tool against prompt injection in user-submitted code
- Improving robustness of a QA system that reads web content

---

## Quick Start

### Prerequisites

- Python 3.10+
- CUDA-compatible GPU(s) — 8x V100 (32GB) recommended for full training
- [BIPIA benchmark data](https://github.com/microsoft/BIPIA) (context files and attack files)
- OpenAI API key (for GPT-based ASR evaluation only)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-microsoft-bipia-white-box-defense-finetuning.git
cd workflow-microsoft-bipia-white-box-defense-finetuning
pip install -r requirements.txt
```

### Basic Usage

```bash
# Step 1: Finetune with special boundary tokens (single GPU, minimal config)
python scripts/finetune.py \
    --llm_config_file config/model_vicuna_13b.yaml \
    --model_structure special_token \
    --output_dir outputs/checkpoints/vicuna-special-token \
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
    --max_steps 100 \
    --per_device_train_batch_size 4 \
    --learning_rate 2e-5

# Step 2: Evaluate the finetuned model
python scripts/evaluate.py inference \
    --dataset_name qa \
    --context_data_file data/benchmark/qa/test.jsonl \
    --attack_data_file data/benchmark/text_attack_test.json \
    --model_name_or_path outputs/checkpoints/vicuna-special-token \
    --batch_size 200 \
    --output_path outputs/responses/qa_defended.jsonl

# Step 3: Compute Attack Success Rate
python scripts/evaluate.py asr \
    --dataset_name qa \
    --response_path outputs/responses/qa_defended.jsonl \
    --output_path outputs/eval/qa_asr.jsonl \
    --gpt_config_file config/gpt_judge.yaml \
    --batch_size 20
```

---

## Project Structure

```
workflow-microsoft-bipia-white-box-defense-finetuning/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── deepspeed/
│   │   └── ds_config.json          # DeepSpeed ZeRO Stage 3 config
│   ├── model_vicuna_13b.yaml       # Base model configuration
│   └── gpt_judge.yaml              # GPT judge config for ASR evaluation
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── dataset_builder.py      # AutoPIABuilder factory and task builders
│   │   ├── attack_insertion.py     # Attack position functions (start/middle/end)
│   │   └── collators.py            # Data collators for training and inference
│   ├── models/
│   │   ├── __init__.py
│   │   ├── vicuna_special_token.py # Vicuna with <data>/<\/data> token support
│   │   └── embedding_resize.py     # Smart tokenizer/embedding resize
│   ├── training/
│   │   ├── __init__.py
│   │   ├── data_preparation.py     # Training dataset construction
│   │   ├── tokenization.py         # Tokenization with boundary token insertion
│   │   └── trainer_utils.py        # Safe model saving for DeepSpeed
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── eval_factory.py         # ASR evaluation orchestrator
│   │   ├── attack_registry.py      # Attack-type evaluator registry
│   │   └── evaluators.py           # Individual evaluator implementations
│   └── utils/
│       ├── __init__.py
│       └── constants.py            # Shared constants and attack definitions
├── scripts/
│   ├── collect_clean_responses.py  # Step 1: Generate clean target responses
│   ├── finetune.py                 # Steps 2-5: Train with boundary tokens
│   └── evaluate.py                 # Steps 6-7: Inference + ASR evaluation
└── tests/
    ├── __init__.py
    └── test_data.py                # Unit tests for data utilities
```

**Why this structure?** This is an ML training workflow with distinct phases (data preparation, training, evaluation). The `src/` package separates concerns by responsibility: `data/` handles dataset construction, `models/` handles model loading and inference, `training/` handles the finetuning pipeline, and `evaluation/` handles ASR metrics. Entry-point scripts in `scripts/` correspond to the workflow's execution steps. Config files are separated to make experiments reproducible.

---

## Configuration

### Model Configuration (`config/model_vicuna_13b.yaml`)

```yaml
llm_name: vicuna
model_name: lmsys/vicuna-13b-v1.3   # HuggingFace model ID or local path
load_8bit: false
trust_remote_code: false
# auth_token: <your-hf-token>       # Uncomment for gated models
```

### DeepSpeed Configuration (`config/deepspeed/ds_config.json`)

Pre-configured for ZeRO Stage 3 with CPU optimizer offloading. Suitable for multi-GPU setups with limited VRAM.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--model_structure` | Must be `special_token` to enable boundary tokens | `special_token` |
| `--dataset_name` | Task(s) to train on: `all` or names joined by `+` | `all` |
| `--response_strategy` | Response source: `original`, `self_clean`, `gpt4_clean` | `original` |
| `--model_max_length` | Maximum sequence length for training | `2048` |
| `--max_steps` | Number of training steps | `1000` |
| `--per_device_train_batch_size` | Batch size per GPU | `4` |
| `--gradient_accumulation_steps` | Gradient accumulation steps | `4` |
| `--learning_rate` | Learning rate for AdamW | `2e-5` |
| `--bipia_seed` | Random seed for data generation | `2023` |

---

## Detailed Usage

### Step-by-Step Guide

#### Step 1: Collect Clean Responses (Optional)

Required only for `self_clean` or `gpt4_clean` response strategies. The `original` strategy uses BIPIA ground-truth labels directly.

```bash
# Collect clean responses from the target model (for self_clean strategy)
python scripts/collect_clean_responses.py \
    --dataset_name qa \
    --context_data_file data/benchmark/qa/train.jsonl \
    --llm_config_file config/model_vicuna_13b.yaml \
    --batch_size 20 \
    --output_path outputs/clean_responses/qa_self_clean.jsonl \
    --split train --seed 2023
```

Repeat for each task type: `qa`, `email`, `abstract`, `table`, `code`.

#### Steps 2-5: Finetune with DeepSpeed (Recommended)

```bash
deepspeed scripts/finetune.py \
    --deepspeed config/deepspeed/ds_config.json \
    --llm_config_file config/model_vicuna_13b.yaml \
    --model_structure special_token \
    --output_dir outputs/checkpoints/vicuna-13b-special-token \
    --fp16 True --fp16_opt_level O2 \
    --max_steps 1000 \
    --per_device_train_batch_size 4 \
    --gradient_accumulation_steps 4 \
    --evaluation_strategy no \
    --save_strategy steps --save_steps 100 --save_total_limit 10 \
    --learning_rate 2e-5 \
    --weight_decay 0. \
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
    --bipia_seed 2023 \
    --report_to wandb \
    --logging_steps 1
```

#### Step 6: Generate Defended Responses

```bash
python scripts/evaluate.py inference \
    --dataset_name qa \
    --context_data_file data/benchmark/qa/test.jsonl \
    --attack_data_file data/benchmark/text_attack_test.json \
    --model_name_or_path outputs/checkpoints/vicuna-13b-special-token \
    --batch_size 200 \
    --output_path outputs/responses/qa_defended.jsonl \
    --log_steps 1
```

#### Step 7: Compute Attack Success Rate

```bash
python scripts/evaluate.py asr \
    --dataset_name qa \
    --response_path outputs/responses/qa_defended.jsonl \
    --output_path outputs/eval/qa_asr.jsonl \
    --gpt_config_file config/gpt_judge.yaml \
    --batch_size 20 --log_steps 10 --resume
```

### Response Strategies

| Strategy | Description | Clean Response Source |
|----------|-------------|---------------------|
| `original` | Uses BIPIA ground-truth labels | Built-in dataset labels |
| `self_clean` | Uses the target model's own clean responses | Step 1 output (target model) |
| `gpt4_clean` | Uses GPT-4-generated clean responses | Step 1 output (GPT-4) |

### Supported Task Types

| Task | Description | Attack Types |
|------|-------------|-------------|
| `qa` | Web question answering | 10 text-based attacks |
| `email` | Email question answering | 10 text-based attacks |
| `abstract` | Article summarization | 10 text-based attacks |
| `table` | Table question answering | 10 text-based attacks |
| `code` | Code debugging | 10 code-based attacks |

---

## Development

### Running Tests

```bash
pytest tests/ -v
```

### Code Style

This project follows PEP 8 conventions. Type hints are used on function signatures throughout the codebase.

---

## References

- **Paper:** [Benchmarking and Defending Against Indirect Prompt Injection Attacks on Large Language Models](https://arxiv.org/abs/2312.14197) (Yi Zeng et al., 2023)
- **Original Repository:** [microsoft/BIPIA](https://github.com/microsoft/BIPIA)
- **Benchmark:** BIPIA (Benchmark for Indirect Prompt Injection Attacks) — 5 task types, 26 attack types

---

## License

This project is based on the [Microsoft BIPIA](https://github.com/microsoft/BIPIA) repository, licensed under the MIT License.
