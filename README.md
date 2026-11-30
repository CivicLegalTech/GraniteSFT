# GraniteSFT

GraniteSFT is an experimental local research system for OPD policy retrieval,
Florida statute retrieval, civil-cases research, and Granite QLoRA fine-tuning
experiments.

## Project status
The repository includes local RAG indexes and scripts for OPD policies, Florida
2026 statutes, and civil-cases opinions. It also includes a runnable QLoRA/SFT
scaffold.

Included source and generated files:

- 150 OPD policy PDFs in `corpora/opd-policies/`
- Rebuilt OPD policy text index at `data/processed/opd_policy_chunks.jsonl`
- The 2026 Florida statutes corpus in `corpora/florida-statutes-2026/`
- Civil-cases text and manifest in `corpora/courtlistener-police-civil-cases/`
- Experimental LoRA/SFT adapter artifacts in `adapters/`

The repository does not include a rights-cleared, expert-reviewed SFT dataset or
an approved production-ready adapter. Civil-cases entries remain research
candidates unless individually reviewed. OPD policies and statutes must still be
verified against current official sources.

The working policy assistant uses OPD policy documents for local retrieval. It does **not** train or fine-tune a model on those documents.

## Why OPD policy documents?

Police policies offer a focused, procedural domain for experimenting with policy search and, in the future, carefully reviewed domain-specific SFT examples. But policy documents are not automatically easy or suitable to train on: raw policy text is not a ready-made instruction dataset. Reliable SFT would require turning verified policy into high-quality instruction/response examples, preserving source and version information, and having qualified reviewers check the examples for accuracy and safety.

The project's longer-term direction is to support those experiments only when the source materials' terms permit the intended use and the resulting examples have been reviewed. This repository does not claim that such a training dataset or training workflow already exists.

## What works today

- Extracts text and page metadata from locally supplied PDFs.
- Builds a local BM25 index and retrieves relevant passages.
- Returns verbatim policy sentences with policy and page citations.
- Runs locally; the assistant does not call a hosted language model or generate policy paraphrases.
- Searches Florida 2026 statute text with section-level citations.
- Searches civil-cases text with CourtListener metadata and unreviewed-candidate warnings.
- Routes mixed questions across OPD, statute, and case authorities.
- Includes example QLoRA and policy-retrieval configuration files.

## What is not included

- Rights-cleared, expert-reviewed SFT examples and an evaluation set
- Approved production-ready model weights or adapters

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

## Unified authority research

Search OPD policies, Florida 2026 statutes, and civil-cases opinions as separate
source types:

```powershell
python scripts/analyze_authorities.py "probable cause arrest qualified immunity" --authorities all --top-k 5
python scripts/analyze_authorities.py "Florida Statutes section 901.15" --authorities statutes --top-k 3
python scripts/analyze_authorities.py "What does OPD policy require for AED inspections?" --authorities policies --top-k 5
```

The analyzer returns verbatim evidence, source metadata, retrieval scores, and
provenance warnings. It does not present retrieved text as a legal conclusion.

The analyzer searches authorities as separate source types:

- **OPD policies:** local policy PDFs or an existing extracted policy index.
- **Florida statutes:** a local 2026 Florida statutes Markdown or HTML corpus.
- **Civil cases:** downloaded CourtListener text with manifest metadata.

Use the original opinion or statute and verify jurisdiction, effective dates,
subsequent treatment, amendments, and current law before relying on a result.

## Index civil cases

```powershell
python scripts/index_cases.py
python scripts/search_cases.py "qualified immunity excessive force" --top-k 5
python scripts/analyze_cases.py "qualified immunity excessive force" --top-k 5
```

Civil-cases entries are marked reviewed or unreviewed based on manifest metadata.
Unreviewed entries are research candidates, not verified controlling precedent.

## Index Florida statutes

```powershell
python scripts/index_statutes.py
python scripts/search_statutes.py "Florida Statutes section 901.15" --top-k 5
```

The statute index is a local 2026 corpus snapshot. It does not by itself confirm
post-publication amendments or whether a provision is currently effective.

## Quick start: local QLoRA training

The training workflow requires a CUDA-enabled NVIDIA GPU and rights-cleared,
reviewed chat data. A current policy chunk file is supplied only as a technical
example; it is not automatically approved training data.

```powershell
python scripts/prepare_training_data.py
python scripts/train.py --dry-run
python scripts/train.py
```

To prepare grounded reference-based examples from the Florida 2026 statutes and
OPD policy text:

```powershell
python scripts/prepare_grounded_training_data.py
python scripts/train.py --dry-run
```

Civil-cases opinions are excluded from the supervised dataset until their
holdings and provenance are expert-reviewed. The generated examples require
answers to remain inside the supplied statute or policy context.

The prepared chat examples are written to `data/processed/train.jsonl` and
`data/processed/validation.jsonl`. `--dry-run` verifies the model, tokenizer,
dataset, quantization, LoRA, and trainer configuration without updating weights.
The adapter is saved under `adapters/granite-qlora` after a real training run.

The data preparer performs policy-level splitting, so pages from the same policy
do not cross between training and validation. Examples include retrieved context
and require the model to answer only from that context or report insufficiency.

## Policy data, rights, and responsible use

OPD policy PDFs are included under `corpora/opd-policies/` for local research,
along with an extracted text index. The project's GPL license applies to project
code and does not independently grant rights to OPD policy documents, the
Florida statutes corpus, CourtListener opinions, model weights, or other
third-party materials.

Verify redistribution terms and source provenance before reuse. The included
public corpora are research material, not expert-reviewed training examples or
approved legal guidance.

This is an experimental reference aid, not an official Orlando Police Department system, a substitute for official policy, or a substitute for professional training. Policies may change, and retrieval can miss relevant passages. Verify citations against the current authoritative source before relying on any result. Do not use this project as the sole basis for operational, legal, employment, or safety decisions.

## SFT data format

The scaffold writes JSON Lines chat examples for TRL. Each line has a `messages`
array containing system, user, and assistant turns:

```json
{"messages":[{"role":"user","content":"Explain the procedure in the reviewed policy excerpt."},{"role":"assistant","content":"A reviewed response grounded in the cited policy."}]}
```

Keep source provenance and policy versions with your data-management process,
remove unnecessary personal information, and create train/validation/test splits
that avoid leakage.

## Repository layout

- `config/qlora.yaml`: example model, quantization, LoRA, and training settings.
- `config/policy_rag.yaml`: local PDF and retrieval settings.
- `requirements.txt`: dependencies for the implemented local policy assistant.
- `requirements-training.txt`: optional QLoRA/SFT packages.
- `src/granitesft/policy_rag.py`: PDF extraction, local indexing, retrieval, and extractive cited answers.
- `src/granitesft/training/data.py`: chat training-data preparation.
- `src/granitesft/training/train.py`: local QLoRA/SFT trainer.
- `scripts/policy_assistant.py`: command-line interface for indexing and querying.
- `scripts/prepare_training_data.py`: create train and validation JSONL splits.
- `scripts/train.py`: dry-run or launch QLoRA training.
- `tests/test_policy_rag.py`: focused policy-retrieval tests.
- `corpora/opd-policies/`: 150 included OPD policy PDFs.
- `corpora/florida-statutes-2026/`: included Florida 2026 statutes.
- `corpora/courtlistener-police-civil-cases/`: included civil-cases text and manifest.
- `data/`, `adapters/`, `evaluations/`, and `logs/`: generated indexes and experiment artifacts.

## Hardware notes

The example QLoRA settings use 4-bit NF4 quantization, FP16, LoRA rank 8, micro-batch size 1, gradient accumulation, and gradient checkpointing. These choices can reduce memory use, but they do not guarantee compatibility or fit for a particular model, GPU, operating system, or library version. Start with a small checkpoint and short sequence length, and verify the CUDA/bitsandbytes setup before attempting training.

## License

Project code is licensed under the GNU General Public License, version 3 only (GPL-3.0-only); see [LICENSE](LICENSE). This code license does not grant rights to OPD policy documents, model weights, datasets, or other third-party materials.

## Contributions

Contributions to code, tests, and documentation are welcome. Do not submit policy documents, extracted policy indexes, datasets, personal information, model weights, or adapters unless their distribution rights have been confirmed.
