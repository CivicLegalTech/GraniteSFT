"""QLoRA supervised fine-tuning entry point."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
import yaml
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer


PROJECT_ROOT = Path(__file__).resolve().parents[3]


def project_path(value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_config(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)
    if not isinstance(config, dict):
        raise ValueError("Training config must contain a YAML mapping")
    return config


def validate_chat_jsonl(path: Path) -> int:
    if not path.is_file():
        raise FileNotFoundError(f"Chat data file not found: {path}")

    count = 0
    fingerprints: set[str] = set()
    with path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path} at line {line_number}") from exc
            messages = row.get("messages")
            if not isinstance(messages, list) or len(messages) < 2:
                raise ValueError(
                    f"{path} line {line_number} must contain a messages array"
                )
            roles = [message.get("role") for message in messages if isinstance(message, dict)]
            if "user" not in roles or "assistant" not in roles:
                raise ValueError(
                    f"{path} line {line_number} must contain user and assistant messages"
                )
            for message in messages:
                if not isinstance(message, dict):
                    raise ValueError(f"{path} line {line_number} contains an invalid message")
                if not isinstance(message.get("content"), str) or not message["content"].strip():
                    raise ValueError(
                        f"{path} line {line_number} contains an empty message"
                    )

            fingerprint = json.dumps(row, sort_keys=True, ensure_ascii=False)
            if fingerprint in fingerprints:
                raise ValueError(
                    f"{path} contains duplicate chat example at line {line_number}"
                )
            fingerprints.add(fingerprint)
            count += 1

    if count == 0:
        raise ValueError(f"{path} contains no chat examples")
    return count


def add_assistant_generation_markers(chat_template: str) -> str:
    if "{% generation %}" in chat_template and "{% endgeneration %}" in chat_template:
        return chat_template
    if "{% generation %}" in chat_template or "{% endgeneration %}" in chat_template:
        raise ValueError("Chat template contains an incomplete assistant generation block")

    assistant_start = (
        "    {%- elif message.role == 'assistant' %}\n"
        "        {{- '<|start_of_role|>' + message.role + '<|end_of_role|>' + content.val }}\n"
    )
    assistant_start_replacement = (
        "    {%- elif message.role == 'assistant' %}\n"
        "        {{- '<|start_of_role|>' + message.role + '<|end_of_role|>' }}\n"
        "        {% generation %}{{- content.val }}\n"
    )
    assistant_end = (
        r"        {{- '<|end_of_text|>\n' }}" "\n"
        "    {%- elif message.role == 'tool' %}"
    )
    assistant_end_replacement = (
        r"        {{- '<|end_of_text|>\n' }}{% endgeneration %}" "\n"
        "    {%- elif message.role == 'tool' %}"
    )
    if chat_template.count(assistant_start) != 1 or chat_template.count(assistant_end) != 1:
        raise ValueError(
            "The tokenizer chat template is not the supported Granite template; "
            "assistant-only loss markers cannot be added safely."
        )

    return chat_template.replace(
        assistant_start, assistant_start_replacement, 1
    ).replace(assistant_end, assistant_end_replacement, 1)


def validate_assistant_supervision(
    dataset: Any,
    dataset_name: str,
) -> int:
    supervised_tokens = 0
    empty_examples = 0
    example_count = 0
    for row in dataset:
        if not isinstance(row, dict) or "labels" not in row:
            raise RuntimeError(
                f"The {dataset_name} dataset has no token labels after SFT preparation."
            )
        example_count += 1
        token_count = sum(label != -100 for label in row["labels"])
        supervised_tokens += token_count
        empty_examples += token_count == 0

    if example_count == 0:
        raise RuntimeError(f"The {dataset_name} dataset contains no examples.")
    if empty_examples:
        raise ValueError(
            f"{dataset_name} has {empty_examples} examples with no assistant tokens "
            f"inside max_seq_length. Shorten the prompt/context or increase "
            f"data.max_seq_length before training."
        )
    return supervised_tokens


def validate_training_approval(config: dict[str, Any], train_file: Path) -> None:
    manifest_path = train_file.parent / "training_manifest.json"
    manifest: dict[str, Any] = {}
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    required_status = {
        "rights_status": "rights_cleared",
        "expert_review_status": "reviewed",
        "policy_accuracy_status": "verified",
    }
    missing_approvals = [
        f"{field}={expected}"
        for field, expected in required_status.items()
        if manifest.get(field) != expected
    ]
    if missing_approvals and not bool(
        config.get("training", {}).get("allow_unreviewed_data", False)
    ):
        raise RuntimeError(
            "Training blocked: dataset approval is incomplete "
            f"({', '.join(missing_approvals)}). "
            "Only set allow_unreviewed_data for a non-production experiment."
        )


def validate_output_directory(output_dir: Path, dry_run: bool) -> None:
    if dry_run:
        return
    if output_dir.exists() and (
        not output_dir.is_dir() or any(output_dir.iterdir())
    ):
        raise FileExistsError(
            f"Training output directory is not empty: {output_dir}. "
            "Choose a new output_dir to preserve existing artifacts."
        )


def run_training(config_path: Path, dry_run: bool = False) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available to PyTorch. Training requires an NVIDIA GPU."
        )

    config = load_config(config_path)
    model_config = config["model"]
    data_config = config["data"]
    quant_config = config["quantization"]
    lora_config = config["lora"]
    training_config = config["training"]
    output_dir = project_path(str(training_config["output_dir"]))
    validate_output_directory(output_dir, dry_run)

    model_path = project_path(str(model_config["name_or_path"]))
    if not model_path.is_dir():
        raise FileNotFoundError(f"Local model directory not found: {model_path}")

    train_file = project_path(str(data_config["train_file"]))
    validation_file = project_path(str(data_config["validation_file"]))
    if not train_file.is_file():
        raise FileNotFoundError(
            f"Training data not found: {train_file}. Run scripts/prepare_training_data.py."
        )
    if not validation_file.is_file():
        raise FileNotFoundError(
            f"Validation data not found: {validation_file}. "
            "Run scripts/prepare_training_data.py."
        )

    train_count = validate_chat_jsonl(train_file)
    validation_count = validate_chat_jsonl(validation_file)
    if not dry_run:
        validate_training_approval(config, train_file)

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_path),
        trust_remote_code=bool(model_config.get("trust_remote_code", False)),
        local_files_only=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    assistant_only_loss = bool(training_config.get("assistant_only_loss", True))
    if assistant_only_loss:
        if not isinstance(tokenizer.chat_template, str):
            raise ValueError("Assistant-only loss requires a single string chat template.")
        tokenizer.chat_template = add_assistant_generation_markers(tokenizer.chat_template)

    quantization = BitsAndBytesConfig(
        load_in_4bit=bool(quant_config.get("load_in_4bit", True)),
        bnb_4bit_quant_type=str(quant_config.get("quant_type", "nf4")),
        bnb_4bit_use_double_quant=bool(quant_config.get("double_quant", True)),
        bnb_4bit_compute_dtype=torch.float16,
    )

    dataset = load_dataset(
        "json",
        data_files={
            "train": str(train_file),
            "validation": str(validation_file),
        },
    )

    peft_config = LoraConfig(
        r=int(lora_config["rank"]),
        lora_alpha=int(lora_config["alpha"]),
        lora_dropout=float(lora_config["dropout"]),
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=list(lora_config["target_modules"]),
    )

    args = SFTConfig(
        output_dir=str(output_dir),
        per_device_train_batch_size=int(
            training_config["per_device_train_batch_size"]
        ),
        per_device_eval_batch_size=int(
            training_config["per_device_eval_batch_size"]
        ),
        gradient_accumulation_steps=int(
            training_config["gradient_accumulation_steps"]
        ),
        gradient_checkpointing=bool(training_config["gradient_checkpointing"]),
        fp16=False,
        bf16=False,
        num_train_epochs=float(training_config["num_train_epochs"]),
        max_steps=int(training_config.get("max_steps", -1)),
        learning_rate=float(training_config["learning_rate"]),
        warmup_steps=int(training_config.get("warmup_steps", 10)),
        max_grad_norm=0.3,
        logging_steps=int(training_config["logging_steps"]),
        save_steps=int(training_config["save_steps"]),
        eval_strategy=str(training_config["eval_strategy"]),
        eval_steps=int(training_config["eval_steps"]),
        optim=str(training_config["optim"]),
        max_length=int(data_config["max_seq_length"]),
        packing=False,
        assistant_only_loss=assistant_only_loss,
        pad_token=tokenizer.pad_token,
        report_to="none",
        save_total_limit=2,
        model_init_kwargs={
            "torch_dtype": "float16",
            "local_files_only": True,
        },
    )

    trainer = SFTTrainer(
        model=str(model_path),
        args=args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        processing_class=tokenizer,
        peft_config=peft_config,
        quantization_config=quantization,
    )

    if assistant_only_loss:
        for split_name, prepared_dataset, source_count in (
            ("Training", trainer.train_dataset, train_count),
            ("Validation", trainer.eval_dataset, validation_count),
        ):
            if len(prepared_dataset) != source_count:
                raise ValueError(
                    f"{split_name} preprocessing removed "
                    f"{source_count - len(prepared_dataset)} fully masked examples. "
                    "Shorten prompts/contexts or increase data.max_seq_length."
                )
        train_supervised_tokens = validate_assistant_supervision(
            trainer.train_dataset, "Training"
        )
        validation_supervised_tokens = validate_assistant_supervision(
            trainer.eval_dataset, "Validation"
        )
        print(
            "Assistant-only loss enabled: "
            f"{train_supervised_tokens} training and "
            f"{validation_supervised_tokens} validation target tokens."
        )

    print(
        f"Ready to train on {torch.cuda.get_device_name(0)} "
        f"with {len(dataset['train'])} train examples and "
        f"{len(dataset['validation'])} validation examples."
    )
    if dry_run:
        print("Dry run complete: model, tokenizer, data, LoRA, and trainer loaded.")
        return
    trainer.train()
    trainer.save_model()
    tokenizer.save_pretrained(args.output_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "config" / "qlora.yaml",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Load all training components without starting optimization.",
    )
    args = parser.parse_args()
    run_training(args.config.resolve(), dry_run=args.dry_run)


if __name__ == "__main__":
    main()
