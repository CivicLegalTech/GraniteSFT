# GraniteSFT

A modular starter project for supervised fine-tuning of IBM Granite models with Hugging Face Transformers, TRL, PEFT, and QLoRA. The scaffold does not download a model or dataset and does not start training.

## Project layout

- `config/`: model, quantization, LoRA, and training settings.
- `data/raw/`: source datasets; contents are ignored by Git.
- `data/processed/`: normalized examples ready for tokenization.
- `data/splits/`: reproducible train, validation, and test splits.
- `scripts/`: small command-line entry points for preparation, training, and evaluation.
- `src/granitesft/data/`: dataset loading, validation, and formatting.
- `src/granitesft/modeling/`: model and tokenizer loading, quantization, and adapter setup.
- `src/granitesft/training/`: TRL supervised fine-tuning orchestration.
- `src/granitesft/evaluation/`: generation and task metrics.
- `src/granitesft/policy_rag.py`: local PDF chunking, policy retrieval, and grounded generation.
- `config/policy_rag.yaml`: OPD PDF source, chunking, and retrieval settings.
- `scripts/policy_assistant.py`: build and query the local policy index.
- `adapters/`: saved PEFT adapters; artifacts are ignored by Git.
- `evaluations/`: evaluation reports and generated outputs; artifacts are ignored by Git.
- `logs/`: local run logs; contents are ignored by Git.

## Hardware notes

The starter config uses 4-bit NF4 quantization, FP16, LoRA rank 8, micro-batch size 1, gradient accumulation, and gradient checkpointing. These settings reduce memory use but do not guarantee that a given model fits. Start with the smallest Granite checkpoint available, a short sequence length, and a tiny dataset; monitor GPU memory before scaling up. A 4 GiB GPU is especially constrained, and the Windows CUDA/bitsandbytes combination must be verified in the project environment before training.

See [VENV_SETUP.md](VENV_SETUP.md) for environment setup and CUDA checks.

## Data format

Use JSON Lines for processed examples. Each line should contain a `messages` array in the standard chat format, for example:

```json
{"messages":[{"role":"user","content":"Explain quantization briefly."},{"role":"assistant","content":"Quantization represents values with fewer bits to reduce memory use."}]}
```

Keep raw source data and any sensitive data out of version control. Confirm dataset usage rights and remove private information before fine-tuning.

## Local OPD policy assistant

The policy assistant reads the PDFs from the configured directory in `config/policy_rag.yaml` or the `OPD_POLICY_DIR` environment variable; it does not copy them into the project. It extracts page text and source metadata into a local JSONL index under `data/processed/`, which is ignored by Git. The index is lexical (BM25), works offline, and retains policy/page citations.

Install the requirements in the active Python environment, then from the project root run:

```powershell
$env:OPD_POLICY_DIR = "C:\path\to\OPD_Policies"
python scripts/policy_assistant.py index
python scripts/policy_assistant.py search "What does policy 1101.7 say about AEDs?"
python scripts/policy_assistant.py ask "What does policy 1101.7 say about AEDs?"
```

The environment variable is optional when policy PDFs are placed in `data/raw/OPD_Policies`.

`search` displays the retrieved passages. `ask` ranks and returns verbatim sentences from those passages with policy/page citations; it does not ask a language model to paraphrase policy. Verify the current official source before relying on it. This assistant is a reference aid, not a substitute for official policy or training. Scanned PDFs without extractable text need OCR before indexing.

This retrieval workflow is not SFT: it grounds answers in the current documents without training model weights. SFT examples should be added separately only after policy experts review them.