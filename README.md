CivicLegalTech — GraniteSFT

An Experimental AI Framework for Police Policy Analysis, Legal Research, and Evidence-Based Review

CivicLegalTech is an open-source research and development project exploring how locally operated language models can assist with police-policy research, statutory analysis, civil-rights case research, and structured evidence evaluation.

The project combines:

- Granite LLMs — the underlying language model.
- Supervised Fine-Tuning (SFT) — specialization of model behavior and analytical response patterns.
- QLoRA — memory-efficient parameter-efficient fine-tuning.
- Retrieval-Augmented Generation (RAG) — retrieval of original policies, statutes, and legal authorities.
- Evidence Analysis — structured comparison of documented events against applicable policies and legal requirements.

The long-term objective is to develop a locally deployable research assistant capable of examining documented events, identifying potentially applicable authorities, organizing evidence, identifying factual gaps, and producing traceable analytical reports.

«Core principle: The model should not invent the law, invent evidence, or assume misconduct. It should retrieve source material, evaluate documented facts, explain uncertainty, and identify what additional verification is necessary.»

---

1. Project Overview

Legal and police-policy research requires more than a general-purpose chatbot.

A useful research system must be able to:

1. Locate the applicable policy.
2. Identify relevant statutory provisions.
3. Find potentially relevant court decisions.
4. Distinguish allegations from established facts.
5. Compare documented conduct against applicable requirements.
6. Identify conflicting or missing evidence.
7. Provide traceable source references.
8. Explain the limitations of its conclusions.

GraniteSFT explores a modular architecture that separates these responsibilities rather than relying on one language model to memorize an entire legal knowledge base.

2. System Architecture

The project uses four primary layers.

Component| Responsibility
Granite LLM| Language understanding and generation
SFT / QLoRA| Structured analytical behavior
RAG| Retrieval of source documents
Evidence Analysis| Comparison of facts and applicable authorities

Architecture

              USER INPUT
                  |
                  v
        Incident / Evidence Material
                  |
                  v
          GRANITE LANGUAGE MODEL
                  |
          SFT / QLoRA SPECIALIZATION
                  |
                  v
          RETRIEVAL SYSTEM (RAG)
                  |
        +---------+----------+
        |         |          |
        v         v          v
      OPD      FLORIDA     CIVIL RIGHTS
    POLICIES   STATUTES    CASE RESEARCH
        |         |          |
        +---------+----------+
                  |
                  v
          SOURCE VERIFICATION
                  |
                  v
          EVIDENCE COMPARISON
                  |
                  v
        STRUCTURED ANALYTICAL REPORT
                  |
                  v
       FACTS / ALLEGATIONS / GAPS /
       POTENTIAL ISSUES / CITATIONS

The model is not expected to memorize every source document. The retrieval system supplies relevant source material when a question is asked.

---

3. Why SFT and QLoRA?

Supervised Fine-Tuning (SFT) specializes an existing language model through examples of desired inputs and outputs.

In this project, SFT is intended to teach a Granite model how to approach structured policy and legal research.

The objective is to improve consistency in how the model:

- Organizes incident information.
- Follows analytical instructions.
- Distinguishes facts from allegations.
- Identifies potentially applicable policy requirements.
- Recognizes when evidence is insufficient.
- Explains uncertainty.
- Requests additional information when necessary.
- Produces structured analytical responses.
- Avoids unsupported conclusions.

Why QLoRA?

QLoRA makes fine-tuning more practical on hardware with limited GPU memory.

The technique uses quantization and low-rank adapters to reduce the resources needed to specialize a pretrained model.

Benefits include:

- Reduced GPU memory requirements.
- Smaller training artifacts.
- Lower experimentation costs.
- Preservation of the original base model.
- More practical local experimentation.

The repository includes a QLoRA training implementation and example configuration.

Important: Fine-tuning does not independently establish legal accuracy. Training quality depends on the quality, accuracy, provenance, and review of the training examples.

---

4. Why the Same Policies Are Used in SFT and RAG

This is an intentional architectural decision.

The same Orlando Police Department policy documents can serve two different purposes.

SFT: Teaching the model how to respond

Policy-derived training examples can teach the model how to:

- Interpret policy excerpts.
- Follow structured analytical instructions.
- Identify relevant procedural requirements.
- Explain what information is missing.
- Ground answers in supplied context.

RAG: Giving the model access to the actual policy

The retrieval system stores and searches the original policy material.

This allows the assistant to retrieve:

- Exact policy language.
- Relevant policy sections.
- Page references.
- Supporting passages.
- Source information.

Why both matter

SFT / QLoRA| RAG
Specializes model behavior| Retrieves original information
Teaches response structure| Supplies source documents
Uses reviewed examples| Uses indexed documents
Changes model parameters through training| Does not require retraining to update documents
Does not guarantee factual accuracy| Does not guarantee complete retrieval

SFT teaches the model how to analyze. RAG supplies the material it needs to analyze.

Keeping these responsibilities separate reduces dependence on memorized information and makes source verification possible.

---

5. Included Research Corpora

The repository contains three primary source collections.

Orlando Police Department Policies

"corpora/opd-policies/"

Includes 150 OPD policy PDFs.

Purpose:

- Policy retrieval.
- Procedural research.
- Policy-section identification.
- Policy comparison.
- Source-grounded research.

The extracted policy index is:

"data/processed/opd_policy_chunks.jsonl"

The original documents remain the source of truth.

Florida Statutes — 2026

"corpora/florida-statutes-2026/"

Contains a local Florida statutes corpus for statutory research.

Purpose:

- Locate potentially applicable statutory provisions.
- Retrieve relevant statutory language.
- Support jurisdiction-specific legal research.
- Compare documented conduct against statutory requirements.

The corpus is a snapshot, not a guarantee that every provision reflects the law currently in effect.

Civil Case Research

"corpora/courtlistener-police-civil-cases/"

Contains civil-case research material and manifest metadata.

Purpose:

- Identify potentially relevant cases.
- Research police-related civil litigation.
- Locate opinions discussing constitutional and civil-rights issues.
- Support further examination of relevant judicial decisions.

Retrieved cases must be checked for jurisdiction, precedential status, subsequent treatment, and applicability.

Unreviewed cases are research candidates, not verified controlling precedent.

---

6. Evidence Analysis and Body-Camera Research

One intended application is assisting with the examination of police incident documentation, including body-camera footage and transcripts.

The system is designed to support a structured review process.

Proposed analytical workflow

1. Receive an incident description, transcript, or other evidence.
2. Separate direct observations from allegations and interpretations.
3. Identify relevant factual questions.
4. Retrieve applicable OPD policies.
5. Retrieve potentially applicable Florida statutes.
6. Search relevant civil-case authorities.
7. Compare documented conduct against retrieved requirements.
8. Identify evidence supporting and contradicting potential conclusions.
9. Identify missing footage, records, timestamps, or witness information.
10. Produce a structured report with source references and limitations.

Evidence categories

The intended analytical framework distinguishes:

- Established facts.
- Direct observations.
- Witness statements.
- Allegations.
- Inferences.
- Conflicting accounts.
- Missing evidence.
- Unverified information.

The system should not treat a missing recording as proof of misconduct or assume that an allegation is established simply because it appears in a complaint.

Important distinction

The current repository provides source retrieval and training infrastructure. It does not establish that a fully validated body-camera video analysis system has been implemented.

Video processing, audio transcription, timestamp synchronization, and independent evidence verification require additional development and testing.

---

7. Current Implementation

The repository currently includes:

Feature| Status
OPD policy PDF corpus| Included
Policy text extraction| Implemented
Local BM25 policy retrieval| Implemented
Policy passage citations| Implemented
Florida statute corpus| Included
Florida statute retrieval| Implemented
Civil-case corpus| Included
Civil-case retrieval| Implemented
Multi-authority research| Implemented
QLoRA training implementation| Included
Training data preparation| Included
Training dry-run support| Included
Production-validated legal model| Not established
Expert-validated legal reasoning| Not established
Complete body-camera analysis pipeline| Not established

This distinction is intentional: implemented functionality is separated from experimental objectives and future development.

---

8. Installation

Requirements

- Python 3.10 or later.
- Git.
- VS Code (recommended).
- NVIDIA GPU for local QLoRA training.
- Compatible CUDA and PyTorch configuration for GPU training.

See "VENV_SETUP.md" for environment setup and platform-specific instructions.

Clone the repository:

git clone https://github.com/CivicLegalTech/GraniteSFT.git

cd GraniteSFT

Create a virtual environment:

python -m venv .venv

Activate on Windows:

.venv\Scripts\Activate.ps1

Install retrieval dependencies:

python -m pip install -r requirements.txt

Training dependencies are separate:

python -m pip install -r requirements-training.txt

Install PyTorch and configure CUDA according to your hardware before attempting GPU training.

---

9. Running the Policy Assistant

Set the location of the policy PDFs:

$env:OPD_POLICY_DIR = "C:\path\to\OPD_Policies"

Build the policy index:

python scripts/policy_assistant.py index

Search policies:

python scripts/policy_assistant.py search "What does policy 1101.7 say about AEDs?"

Ask a policy question:

python scripts/policy_assistant.py ask "What does policy 1101.7 say about AEDs?"

The current policy assistant retrieves relevant passages and selects verbatim sentences with citations. It does not use a hosted language model to generate new policy interpretations.

Scanned PDFs may require OCR before indexing.

---

10. Unified Legal Authority Research

Search across multiple authority collections.

Example:

python scripts/analyze_authorities.py "probable cause arrest qualified immunity" --authorities all --top-k 5

Search Florida statutes:

python scripts/analyze_authorities.py "Florida Statutes section 901.15" --authorities statutes --top-k 3

Search OPD policies:

python scripts/analyze_authorities.py "What does OPD policy require for AED inspections?" --authorities policies --top-k 5

The analyzer retrieves relevant passages, metadata, retrieval scores, and provenance warnings.

Retrieved material is research evidence, not an automatic legal determination.

---

11. Civil Case Research

Build the case index:

python scripts/index_cases.py

Search cases:

python scripts/search_cases.py "qualified immunity excessive force" --top-k 5

Analyze case material:

python scripts/analyze_cases.py "qualified immunity excessive force" --top-k 5

Case research must be independently verified against the original judicial opinion.

A retrieved case should not be treated as binding precedent without checking its jurisdiction, court level, procedural history, and subsequent treatment.

---

12. Florida Statute Research

Build the statute index:

python scripts/index_statutes.py

Search:

python scripts/search_statutes.py "Florida Statutes section 901.15" --top-k 5

The included corpus is a 2026 snapshot. Verify amendments, effective dates, and current statutory language before relying on a provision.

---

13. SFT / QLoRA Training

The repository includes training-data preparation and a local QLoRA training implementation.

### Included model and training artifacts

The repository includes the Granite 4.0 350M base model at
`models/granite-4.0-350m/`, trained adapters under `adapters/`, and processed
datasets and manifests under `data/processed/`. The grounded checkpoint is at
`adapters/granite-qlora-grounded/checkpoint-50/`. The base model is licensed under
Apache-2.0; see `models/granite-4.0-350m/LICENSE`.

Large files use Git LFS. After cloning, install Git LFS and fetch the files:

```sh
git lfs install
git lfs pull
```

Step 1: Prepare training data

python scripts/prepare_training_data.py

For grounded examples using OPD policies and Florida statutes:

python scripts/prepare_grounded_training_data.py

Step 2: Review the dataset

Prepared examples are written to:

data/processed/train.jsonl
data/processed/validation.jsonl

Review:

- Source provenance.
- Accuracy of answers.
- Policy and statute versions.
- Rights to use source material.
- Quality of generated examples.
- Training and validation separation.

Automatically generated examples are not automatically expert-approved.

Step 3: Validate the configuration

python scripts/train.py --dry-run

A dry run checks the training configuration without updating model weights.

For a separate grounded experiment, prepare data and validate the isolated recipe:

```powershell
python scripts/prepare_grounded_training_data.py `
  --train data/processed/grounded-experiment/train.jsonl `
  --validation data/processed/grounded-experiment/validation.jsonl
python scripts/train.py --config config/qlora-grounded-experiment.yaml --dry-run
```

The trainer scores assistant responses only and rejects examples whose assistant
answers are truncated from the configured sequence length. The grounded split keeps
policy documents together to prevent pages from the same policy crossing splits.
Generated data is unreviewed by default; actual training remains blocked until
rights, expert review, and policy accuracy are approved in its manifest. This
experiment uses a separate adapter output directory and will not overwrite an
existing adapter.

Step 4: Run training

python scripts/train.py

The adapter is configured to be saved under:

adapters/granite-qlora/

Actual training requires a compatible model, GPU, and properly configured training environment.
The trainer also refuses to use unapproved data or a non-empty output directory.

Training data format

The training scaffold uses JSONL chat examples compatible with the training pipeline.

Example:

{
  "messages": [
    {
      "role": "user",
      "content": "Explain the procedure using the supplied policy excerpt."
    },
    {
      "role": "assistant",
      "content": "The procedure requires the following documented steps..."
    }
  ]
}

The training examples should teach the model to answer using the supplied context and identify when that context is insufficient.

Civil-case opinions are excluded from the supervised dataset until their provenance and legal interpretation have been reviewed.

---

14. Responsible AI and Accuracy

CivicLegalTech is an experimental research project.

Legal research requires accuracy, source verification, and an understanding of jurisdiction.

The system must not:

- Invent statutory provisions.
- Fabricate judicial opinions.
- Invent policy language.
- Treat allegations as established facts.
- Present unverified cases as controlling law.
- Treat retrieval scores as proof of legal relevance.
- Generate unsupported accusations.
- Present experimental model output as a judicial finding.

All important conclusions must be checked against original authoritative sources.

The system is intended to assist research and evidence organization, not replace attorneys, courts, official records, or qualified professional judgment.

---

15. Repository Structure

GraniteSFT/
│
├── adapters/
│   └── granite-qlora/
│
├── config/
│   ├── qlora.yaml
│   └── policy_rag.yaml
│
├── corpora/
│   ├── opd-policies/
│   ├── florida-statutes-2026/
│   └── courtlistener-police-civil-cases/
│
├── data/
│   └── processed/
│
├── scripts/
│   ├── policy_assistant.py
│   ├── analyze_authorities.py
│   ├── index_cases.py
│   ├── search_cases.py
│   ├── analyze_cases.py
│   ├── index_statutes.py
│   ├── search_statutes.py
│   ├── prepare_training_data.py
│   ├── prepare_grounded_training_data.py
│   └── train.py
│
├── src/
│   └── granitesft/
│       ├── policy_rag.py
│       └── training/
│           ├── data.py
│           └── train.py
│
├── tests/
├── requirements.txt
├── requirements-training.txt
├── VENV_SETUP.md
├── LICENSE
└── README.md

---

16. Development Roadmap

The following are development objectives, not claims of completed functionality.

- [x] Establish local OPD policy corpus.
- [x] Implement local policy retrieval.
- [x] Include Florida statute research corpus.
- [x] Include civil-case research corpus.
- [x] Implement multi-authority retrieval.
- [x] Establish Granite QLoRA training scaffold.
- [x] Implement training-data preparation.
- [ ] Develop expert-reviewed SFT datasets.
- [ ] Establish reproducible model evaluation benchmarks.
- [ ] Evaluate fine-tuned models against the original base model.
- [ ] Improve legal source verification.
- [ ] Develop structured evidence-analysis workflows.
- [ ] Integrate body-camera transcripts and synchronized evidence.
- [ ] Evaluate factual accuracy and hallucination rates.
- [ ] Develop a locally deployable integrated research assistant.

---

17. Licensing and Data Rights

Project code is licensed under GNU General Public License v3.0 only (GPL-3.0-only).

See "LICENSE".

The project license does not automatically grant redistribution rights to:

- Orlando Police Department policy documents.
- Florida statute corpus files.
- CourtListener-derived materials.
- Third-party model weights.
- Training datasets.
- Experimental adapters.

Users are responsible for verifying source licenses, redistribution permissions, and applicable terms before reusing or distributing materials.

Do not upload private, confidential, sealed, or otherwise restricted evidence.

---

18. Contributing

Contributions are welcome in:

- Python development.
- Retrieval improvements.
- Training infrastructure.
- Dataset quality control.
- Testing and evaluation.
- Documentation.
- Source provenance and citation systems.
- Evidence-analysis methodology.

Contributions involving third-party source documents or model artifacts must include appropriate rights and provenance information.

---

19. Project Mission

CivicLegalTech explores how open-source AI, local language models, retrieval systems, and structured evidence analysis can make complex policy and legal research more accessible and reproducible.

The project is built around a simple idea:

AI should help people find the evidence, locate the governing authorities, understand what the evidence supports, and recognize what remains unknown.

The objective is not to replace legal judgment with AI.

It is to develop transparent research tools that make it easier to examine information, verify sources, identify inconsistencies, and understand the basis for analytical conclusions.

---

CivicLegalTech
Open-source research and development
Repository: https://github.com/CivicLegalTech/GraniteSFT