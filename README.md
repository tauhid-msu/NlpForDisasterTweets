# NLP with Disaster Tweets

Hugging Face implementation for Kaggle's [Natural Language Processing with Disaster Tweets](https://www.kaggle.com/competitions/nlp-getting-started/overview) competition.

The task is binary text classification: predict whether each tweet describes a real disaster (`1`) or not (`0`). Kaggle scores submissions with F1, so the training script selects the best checkpoint by validation F1.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

## Get the Kaggle Data

Install and configure the Kaggle CLI, then download the competition files:

```bash
pip install kaggle
kaggle competitions download -c nlp-getting-started -p data/raw
unzip data/raw/nlp-getting-started.zip -d data/raw
```

Expected files:

```text
data/raw/train.csv
data/raw/test.csv
data/raw/sample_submission.csv
```

## Train

The default model is `distilbert/distilbert-base-uncased`, which is small enough for a laptop while still using a pretrained transformer.

```bash
python -m disaster_tweets.train \
  --train-file data/raw/train.csv \
  --model-name distilbert/distilbert-base-uncased \
  --output-dir models/distilbert-disaster-tweets \
  --epochs 3
```

Useful options:

```bash
python -m disaster_tweets.train --help
```

Try stronger Hugging Face checkpoints when you have GPU time:

```bash
python -m disaster_tweets.train --model-name microsoft/deberta-v3-small --epochs 4
python -m disaster_tweets.train --model-name vinai/bertweet-base --epochs 4
```

## Predict and Create Submission

```bash
python -m disaster_tweets.predict \
  --model-dir models/distilbert-disaster-tweets \
  --test-file data/raw/test.csv \
  --output-file outputs/submission.csv
```

Upload `outputs/submission.csv` to Kaggle. It contains the required columns:

```text
id,target
```

## Notes

- `keyword` and `location` are kept out of the default model input because they are sparse and noisy. The code is intentionally simple and strong as a first baseline.
- Set `--hub-model-id your-name/model-name --push-to-hub` during training if you want to publish the fine-tuned checkpoint to the Hugging Face Hub.
- If you use `vinai/bertweet-base`, install `emoji` as well; it is included in `requirements.txt`.
