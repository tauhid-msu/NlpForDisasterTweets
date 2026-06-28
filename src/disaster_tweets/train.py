from __future__ import annotations

import argparse
import inspect
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

from .data import LABEL_COLUMN, TEXT_COLUMN, make_train_eval_dataset


ID2LABEL = {0: "NOT_DISASTER", 1: "DISASTER"}
LABEL2ID = {label: idx for idx, label in ID2LABEL.items()}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune a Hugging Face classifier for disaster tweets.")
    parser.add_argument("--train-file", default="data/raw/train.csv", help="Path to Kaggle train.csv.")
    parser.add_argument("--model-name", default="distilbert/distilbert-base-uncased", help="HF model checkpoint.")
    parser.add_argument("--output-dir", default="models/distilbert-disaster-tweets", help="Where to save the model.")
    parser.add_argument("--validation-size", type=float, default=0.15, help="Fraction of training data for validation.")
    parser.add_argument("--max-length", type=int, default=160, help="Maximum token length for each tweet.")
    parser.add_argument("--epochs", type=float, default=3.0, help="Number of training epochs.")
    parser.add_argument("--learning-rate", type=float, default=2e-5, help="Optimizer learning rate.")
    parser.add_argument("--weight-decay", type=float, default=0.01, help="Weight decay.")
    parser.add_argument("--train-batch-size", type=int, default=16, help="Per-device training batch size.")
    parser.add_argument("--eval-batch-size", type=int, default=32, help="Per-device evaluation batch size.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--hub-model-id", default=None, help="Optional Hugging Face Hub repo id.")
    parser.add_argument("--push-to-hub", action="store_true", help="Push the final model to the Hugging Face Hub.")
    return parser.parse_args()


def tokenize_dataset(dataset, tokenizer, max_length: int):
    def tokenize(batch):
        return tokenizer(batch[TEXT_COLUMN], truncation=True, max_length=max_length)

    tokenized = dataset.map(tokenize, batched=True)
    tokenized = tokenized.rename_column(LABEL_COLUMN, "labels")
    keep_columns = {"input_ids", "attention_mask", "labels"}
    if "token_type_ids" in tokenized["train"].column_names:
        keep_columns.add("token_type_ids")
    return tokenized.remove_columns(
        [col for col in tokenized["train"].column_names if col not in keep_columns]
    )


def compute_metrics(eval_prediction):
    logits, labels = eval_prediction
    predictions = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, predictions),
        "f1": f1_score(labels, predictions),
    }


def build_training_args(args: argparse.Namespace) -> TrainingArguments:
    kwargs = {
        "output_dir": args.output_dir,
        "learning_rate": args.learning_rate,
        "per_device_train_batch_size": args.train_batch_size,
        "per_device_eval_batch_size": args.eval_batch_size,
        "num_train_epochs": args.epochs,
        "weight_decay": args.weight_decay,
        "save_strategy": "epoch",
        "load_best_model_at_end": True,
        "metric_for_best_model": "f1",
        "greater_is_better": True,
        "logging_steps": 25,
        "report_to": "none",
        "push_to_hub": args.push_to_hub,
        "hub_model_id": args.hub_model_id,
    }

    # Transformers renamed evaluation_strategy to eval_strategy; support both.
    signature = inspect.signature(TrainingArguments)
    if "eval_strategy" in signature.parameters:
        kwargs["eval_strategy"] = "epoch"
    else:
        kwargs["evaluation_strategy"] = "epoch"

    return TrainingArguments(**kwargs)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    dataset = make_train_eval_dataset(args.train_file, args.validation_size, args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    tokenized = tokenize_dataset(dataset, tokenizer, args.max_length)

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=2,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    trainer_kwargs = {
        "model": model,
        "args": build_training_args(args),
        "train_dataset": tokenized["train"],
        "eval_dataset": tokenized["validation"],
        "data_collator": DataCollatorWithPadding(tokenizer=tokenizer),
        "compute_metrics": compute_metrics,
    }
    if "processing_class" in inspect.signature(Trainer).parameters:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = Trainer(**trainer_kwargs)

    trainer.train()
    metrics = trainer.evaluate()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    if args.push_to_hub:
        trainer.push_to_hub()

    print("Validation metrics:")
    for key, value in sorted(metrics.items()):
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")


if __name__ == "__main__":
    main()
