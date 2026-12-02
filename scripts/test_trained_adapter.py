"""Generate a few answers with the local base model and trained LoRA adapter."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

import sys
PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROJECT_SRC = PROJECT_ROOT / "src"
sys.path.insert(0, str(PROJECT_SRC))
from granitesft.policy_rag import load_index, search_policy_chunks  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        type=Path,
        default=PROJECT_ROOT / "models" / "granite-4.0-350m",
    )
    parser.add_argument(
        "--adapter",
        type=Path,
        default=PROJECT_ROOT / "adapters" / "granite-qlora-grounded",
    )
    parser.add_argument("questions", nargs="*", type=str)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(
        str(args.model),
        local_files_only=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    base = AutoModelForCausalLM.from_pretrained(
        str(args.model),
        quantization_config=quantization,
        torch_dtype=torch.float16,
        local_files_only=True,
    )
    model = PeftModel.from_pretrained(base, str(args.adapter), local_files_only=True)
    model.eval()

    questions = args.questions or [
        'What is stated in Policy 1101.7, "Life Saving Devices", on page 1?',
        'What is stated in Policy 1101.7, "Life Saving Devices", on page 2?',
        'What is stated in Policy 1128.27, "Use of Force", on page 4?',
    ]

    index_path = PROJECT_ROOT / "data" / "processed" / "opd_policy_chunks.jsonl"
    chunks = load_index(index_path)

    for question in questions:
        results = search_policy_chunks(question, chunks, top_k=3)
        if results:
            context = "\n\n".join(
                f'{chunk.text}\nSource: {chunk.citation}'
                for chunk, _score in results
            )
        else:
            context = "No relevant policy text was retrieved."
        messages = [
            {
                "role": "system",
                "content": (
                    "Answer only from the retrieved policy context. "
                    "Preserve the source citations. If the context does not "
                    "support an answer, say that the available context is insufficient."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"{question}\n\nRetrieved context:\n{context}"
                ),
            },
        ]
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            output = model.generate(
                **inputs,
                max_new_tokens=120,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        answer = tokenizer.decode(
            output[0][inputs.input_ids.shape[1]:],
            skip_special_tokens=True,
        ).strip()
        print(f"\nQ: {question}\nA: {answer}")


if __name__ == "__main__":
    main()
