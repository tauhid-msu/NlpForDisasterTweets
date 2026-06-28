from __future__ import annotations

from pathlib import Path

import pandas as pd
from datasets import Dataset, DatasetDict
from sklearn.model_selection import train_test_split


TEXT_COLUMN = "text"
LABEL_COLUMN = "target"
ID_COLUMN = "id"


def read_kaggle_csv(path: str | Path, require_labels: bool) -> pd.DataFrame:
    """Read a Kaggle CSV and validate the columns used by the pipeline."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Could not find {path}")

    df = pd.read_csv(path)
    required = {ID_COLUMN, TEXT_COLUMN}
    if require_labels:
        required.add(LABEL_COLUMN)

    missing = required.difference(df.columns)
    if missing:
        missing_cols = ", ".join(sorted(missing))
        raise ValueError(f"{path} is missing required column(s): {missing_cols}")

    df[TEXT_COLUMN] = df[TEXT_COLUMN].fillna("").astype(str)
    if require_labels:
        df[LABEL_COLUMN] = df[LABEL_COLUMN].astype(int)
    return df


def make_train_eval_dataset(
    train_file: str | Path,
    validation_size: float,
    seed: int,
) -> DatasetDict:
    """Load Kaggle train.csv and create a stratified train/validation split."""
    df = read_kaggle_csv(train_file, require_labels=True)

    train_df, eval_df = train_test_split(
        df,
        test_size=validation_size,
        random_state=seed,
        stratify=df[LABEL_COLUMN],
    )

    return DatasetDict(
        {
            "train": Dataset.from_pandas(train_df.reset_index(drop=True), preserve_index=False),
            "validation": Dataset.from_pandas(eval_df.reset_index(drop=True), preserve_index=False),
        }
    )


def make_test_dataset(test_file: str | Path) -> Dataset:
    """Load Kaggle test.csv for inference."""
    return Dataset.from_pandas(read_kaggle_csv(test_file, require_labels=False), preserve_index=False)
