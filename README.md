# CRAM Anonymous Artifact

This repository contains the anonymized code artifact for the submitted paper on CRAM, an auditable multi-agent framework for credit decision support.

The artifact is organized for anonymous review. It contains the source code and fixed experiment configuration for rerunning the core experiments.

## Setup

Python 3.10+ is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For LLM-based runs, set an API key in the environment:

```bash
export OPENAI_API_KEY="your_api_key_here"
```

If you use an OpenAI-compatible endpoint, edit `config.yaml`. The checked-in configuration intentionally contains no secrets.

## Classical Baselines

```bash
python run_classical_multiseed.py \
  --config config.yaml \
  --seeds 0,1,2,3,4 \
  --test-size 0.4 \
  --tag lr_svm_nn_main
```

## Prompt-Only LLM Baselines

Run one method/key/seed:

```bash
python run_llm_method.py <benchmark_key> \
  --method "Zero-Shot" \
  --seed 0 \
  --config config.yaml \
  --no-trace-console
```

Supported methods:

- `Zero-Shot`
- `Few-Shot`
- `Chain-of-Thought (CoT)`
- `Single-Agent Multi-Prompt`

## CRAM

```bash
python run_multiseed_eval.py <benchmark_key> config.yaml \
  --seeds 0,1,2,3,4 \
  --mode cram \
  --batch-size 5
```

## Component Ablations

```bash
python run_ablation_eval.py <benchmark_key> config.yaml \
  --seeds 0,1,2,3,4 \
  --variants all
```
