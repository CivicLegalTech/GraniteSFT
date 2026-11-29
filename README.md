# GraniteSFT

GraniteSFT is an open-source experimental project for exploring Granite model customization and policy-grounded question answering. It currently provides QLoRA configuration examples and a local Orlando Police Department (OPD) policy retrieval assistant.

## Project status

The repository is a **starter scaffold, not an end-to-end fine-tuning system**. It does not currently include an SFT trainer, a curated training dataset, or trained model weights. The QLoRA configuration is an example configuration; it does not start training or guarantee that a model will fit on a particular GPU.

The working policy assistant uses OPD policy documents for local retrieval. It does **not** train or fine-tune a model on those documents.

## Why OPD policy documents?

Police policies offer a focused, procedural domain for experimenting with policy search and, in the future, carefully reviewed domain-specific SFT examples. But policy documents are not automatically easy or suitable to train on: raw policy text is not a ready-made instruction dataset. Reliable SFT would require turning verified policy into high-quality instruction/response examples, preserving source and version information, and having qualified reviewers check the examples for accuracy and safety.

The project's longer-term direction is to support those experiments only when the source materials' terms permit the intended use and the resulting examples have been reviewed. This repository does not claim that such a training dataset or training workflow already exists.

## What works today

- Extracts text and page metadata from locally supplied PDFs.
- Builds a local BM25 index and retrieves relevant passages.
- Returns verbatim policy sentences with policy and page citations.
- Runs locally; the assistant does not call a hosted language model or generate policy paraphrases.
- Includes example QLoRA and policy-retrieval configuration files.

## What is not included

- A runnable QLoRA/SFT trainer or training-data preparation pipeline.
- An SFT dataset, evaluation set, model checkpoint, or adapter.
- OPD policy PDFs or the extracted policy index.

## Quick start: local policy retrieval

Use Python 3.10 or later. See [VENV_SETUP.md](VENV_SETUP.md) for environment setup and platform-specific CUDA notes. Install the dependencies for the implemented policy retrieval assistant:

```powershell
python -m pip install -r requirements.txt
```

The optional QLoRA/SFT package list is in `requirements-training.txt`. It is provided for future training work; this repository does not yet include a runnable trainer. Follow the platform-specific PyTorch/CUDA setup in [VENV_SETUP.md](VENV_SETUP.md) before installing that optional set.

Set `OPD_POLICY_DIR` to a local folder containing policy PDFs. You can instead place the PDFs in the default `data/raw/OPD_Policies` directory.

```powershell
$env:OPD_POLICY_DIR = "C:\path\to\OPD_Policies"
python scripts/policy_assistant.py index
python scripts/policy_assistant.py search "What does policy 1101.7 say about AEDs?"
python scripts/policy_assistant.py ask "What does policy 1101.7 say about AEDs?"
```

`search` displays retrieved passages. `ask` selects verbatim sentences from those passages and includes citations; it does not use a model to compose a new policy answer. Scanned PDFs without extractable text require OCR before indexing.

## Policy data, rights, and responsible use

OPD policy documents are external source materials, not project code. They are **not included** in this repository, and the project's GPL license does not apply to them. Obtain documents from an appropriate source and independently verify the source terms before copying, indexing, redistributing, converting them into training examples, or using them to train a model. Public availability alone does not establish permission for every use.

The local index is derived from the documents and may contain their text. It is also excluded from version control. Do not upload policy PDFs, extracted indexes, personal information, or other materials unless you have confirmed you have the right to share them.

This is an experimental reference aid, not an official Orlando Police Department system, a substitute for official policy, or a substitute for professional training. Policies may change, and retrieval can miss relevant passages. Verify citations against the current authoritative source before relying on any result. Do not use this project as the sole basis for operational, legal, employment, or safety decisions.

## Future SFT data format

If you create a rights-cleared, expert-reviewed SFT dataset, the scaffold's documented format is JSON Lines with one chat example per line:

```json
{"messages":[{"role":"user","content":"Explain the procedure in the reviewed policy excerpt."},{"role":"assistant","content":"A reviewed response grounded in the cited policy."}]}
```

Keep source provenance and policy versions with your data-management process, remove unnecessary personal information, and create train/validation/test splits that avoid leakage. The example above is a format illustration, not an existing project training example.

## Repository layout

- `config/qlora.yaml`: example model, quantization, LoRA, and training settings.
- `config/policy_rag.yaml`: local PDF and retrieval settings.
- `requirements.txt`: dependencies for the implemented local policy assistant.
- `requirements-training.txt`: optional QLoRA/SFT packages; no trainer is included yet.
- `src/granitesft/policy_rag.py`: PDF extraction, local indexing, retrieval, and extractive cited answers.
- `scripts/policy_assistant.py`: command-line interface for indexing and querying.
- `tests/test_policy_rag.py`: focused policy-retrieval tests.
- `data/`, `adapters/`, `evaluations/`, and `logs/`: local working locations; generated or private contents are excluded by `.gitignore`.

## Hardware notes

The example QLoRA settings use 4-bit NF4 quantization, FP16, LoRA rank 8, micro-batch size 1, gradient accumulation, and gradient checkpointing. These choices can reduce memory use, but they do not guarantee compatibility or fit for a particular model, GPU, operating system, or library version. Start with a small checkpoint and short sequence length, and verify the CUDA/bitsandbytes setup before attempting training.

## License

Project code is licensed under the GNU General Public License, version 3 only (GPL-3.0-only); see [LICENSE](LICENSE). This code license does not grant rights to OPD policy documents, model weights, datasets, or other third-party materials.

## Contributions

Contributions to code, tests, and documentation are welcome. Do not submit policy documents, extracted policy indexes, datasets, personal information, model weights, or adapters unless their distribution rights have been confirmed.
