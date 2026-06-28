from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding

from .data import ID_COLUMN, TEXT_COLUMN, make_test_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a Kaggle submission from a fine-tuned model.")
    parser.add_argument("--model-dir", default="models/distilbert-disaster-tweets", help="Saved model directory.")
    parser.add_argument("--test-file", default="data/raw/test.csv", help="Path to Kaggle test.csv.")
    parser.add_argument("--output-file", default="outputs/submission.csv", help="Submission CSV path.")
    parser.add_argument("--max-length", type=int, default=160, help="Maximum token length for each tweet.")
    parser.add_argument("--batch-size", type=int, default=64, help="Inference batch size.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_file = Path(args.output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    raw_dataset = make_test_dataset(args.test_file)
    ids = raw_dataset[ID_COLUMN]

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir)

    def tokenize(batch):
        return tokenizer(batch[TEXT_COLUMN], truncation=True, max_length=args.max_length)

    tokenized = raw_dataset.map(tokenize, batched=True)
    keep_columns = {"input_ids", "attention_mask"}
    if "token_type_ids" in tokenized.column_names:
        keep_columns.add("token_type_ids")
    tokenized = tokenized.remove_columns([col for col in tokenized.column_names if col not in keep_columns])
    tokenized.set_format("torch")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    predictions: list[int] = []
    data_loader = DataLoader(
        tokenized,
        batch_size=args.batch_size,
        collate_fn=DataCollatorWithPadding(tokenizer=tokenizer),
    )

    with torch.no_grad():
        for batch in data_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            logits = model(**batch).logits
            predictions.extend(np.argmax(logits.detach().cpu().numpy(), axis=-1).astype(int).tolist())

    pd.DataFrame({ID_COLUMN: ids, "target": predictions}).to_csv(output_file, index=False)
    print(f"Wrote {len(predictions)} predictions to {output_file}")


if __name__ == "__main__":
    main()
