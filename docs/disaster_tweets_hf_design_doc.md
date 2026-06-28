# Design Doc: Disaster Tweets Classification with Hugging Face

This design document summarizes the implementation details in this project and maps them to ML infrastructure concerns. The project solves Kaggle's Natural Language Processing with Disaster Tweets competition as a binary text classification system using Hugging Face resources.

## Project at a Glance

The Kaggle task is to predict whether a tweet reports a real disaster.

- Input training data: `train.csv` with `id`, `text`, and `target`.
- Input test data: `test.csv` with `id` and `text`.
- Output submission: `submission.csv` with `id` and `target`.
- Objective: maximize F1, which matters more than raw accuracy when false positives and false negatives have different practical meaning.

The implementation lives in:

- `src/disaster_tweets/data.py`: CSV validation, cleaning, and train/validation split.
- `src/disaster_tweets/train.py`: Hugging Face fine-tuning pipeline.
- `src/disaster_tweets/predict.py`: batch inference and Kaggle submission generation.
- `README.md`: commands for setup, training, and prediction.

## Why Hugging Face Is a Good Fit

This problem is small enough to train locally but realistic enough to discuss production ML infrastructure. Hugging Face gives us reusable primitives that mirror production patterns:

- `datasets.Dataset` and `DatasetDict` for structured data processing.
- `AutoTokenizer` for model-compatible tokenization.
- `AutoModelForSequenceClassification` for loading a pretrained transformer with a classification head.
- `Trainer` and `TrainingArguments` for training orchestration.
- `DataCollatorWithPadding` for efficient dynamic batching.
- Optional Hugging Face Hub publishing for model registry-style workflows.

Useful official resources:

- Hugging Face text classification task guide: https://huggingface.co/docs/transformers/tasks/sequence_classification
- Hugging Face `Trainer` API: https://huggingface.co/docs/transformers/main_classes/trainer
- Hugging Face Datasets loading guide: https://huggingface.co/docs/datasets/loading
- Hugging Face Accelerate docs: https://huggingface.co/docs/accelerate/index
- Hugging Face Hub docs: https://huggingface.co/docs/hub/index

## Data Contract and Validation

`data.py` treats the Kaggle CSV schema as a contract:

```python
required = {"id", "text"}
if require_labels:
    required.add("target")
```

This is an infra-relevant decision. Instead of letting the model fail later with an opaque tokenizer or tensor error, the pipeline validates required columns at the boundary.

Interview points:

- Schema validation catches bad data early.
- Data contracts should be explicit at ingestion boundaries.
- Missing text is normalized to an empty string so tokenization does not fail.
- Labels are cast to `int`, which avoids silent metric bugs from string labels.

Production extension:

- Use Great Expectations, Pandera, TFDV, or a feature store schema.
- Validate label domain: `target` must be only `0` or `1`.
- Add row-count checks and duplicate `id` checks.

## Train/Validation Split

The implementation uses a stratified split:

```python
train_test_split(..., stratify=df["target"])
```

That keeps class proportions stable between train and validation. This matters because F1 is sensitive to class balance.

Interview points:

- Random splits can accidentally produce skewed validation data.
- Stratification improves metric reliability for classification.
- Reproducibility comes from the fixed `seed`.
- For production, the split strategy should match the future serving distribution.

Production extension:

- Use time-based splits if data has temporal drift.
- Save split assignments so experiments are comparable.
- Track data version, code version, seed, and model checkpoint together.

## Tokenization Strategy

The training and prediction scripts both use:

```python
AutoTokenizer.from_pretrained(model_name, use_fast=True)
```

This delegates tokenizer choice to the model checkpoint. That is important because BERT, DistilBERT, DeBERTa, RoBERTa, and BERTweet do not all tokenize text the same way.

The current max length is `160`, which is enough for tweets while avoiding unnecessary padding and compute.

Interview points:

- Tokenizer and model checkpoint are a coupled artifact.
- Serving must use the exact tokenizer saved with the trained model.
- Truncation is acceptable here because tweets are short.
- `DataCollatorWithPadding` pads dynamically per batch, which is more efficient than padding every example to max length in advance.

Production extension:

- Log sequence length distribution before choosing `max_length`.
- Monitor truncation rate.
- Keep tokenizer files in the model artifact or model registry.

## Model Choice

The default checkpoint is:

```text
distilbert/distilbert-base-uncased
```

This is a practical baseline: fast, small, and strong enough for a first pass. The README also suggests stronger checkpoints such as:

- `microsoft/deberta-v3-small`
- `vinai/bertweet-base`

Interview points:

- A baseline should optimize for iteration speed first.
- Model choice is an infra tradeoff among quality, latency, memory, cost, and operational complexity.
- Tweet-specific models can improve accuracy but may introduce extra preprocessing dependencies.

Production extension:

- Benchmark multiple checkpoints with the same split.
- Track latency and memory, not only F1.
- Consider distillation or quantization for serving.

## Training Orchestration

`train.py` uses Hugging Face `Trainer`, which provides a reusable training loop:

```python
Trainer(
    model=model,
    args=training_args,
    train_dataset=...,
    eval_dataset=...,
    data_collator=...,
    compute_metrics=...
)
```

The key training choices are:

- Evaluate every epoch.
- Save every epoch.
- Load the best model at the end.
- Select best checkpoint by validation F1.
- Disable external logging by default with `report_to="none"`.

Interview points:

- Training loops need checkpointing, evaluation, metric computation, and device handling.
- `Trainer` abstracts common distributed and mixed precision concerns.
- The best checkpoint should be selected by the business-aligned metric, not necessarily loss.
- Logging integrations should be explicit, not surprising defaults.

Production extension:

- Add experiment tracking with W&B, MLflow, or a platform-native tracker.
- Store checkpoints in durable object storage.
- Use CI or scheduled pipelines to run data validation and smoke training.
- Run training with Accelerate, DeepSpeed, or managed GPU jobs when scaling.

## Metrics and F1

The Kaggle competition uses F1, so the implementation computes:

```python
f1_score(labels, predictions)
```

Accuracy is also logged as a secondary metric.

Why F1 matters:

- Precision answers: of predicted disasters, how many were real?
- Recall answers: of real disasters, how many did we catch?
- F1 balances precision and recall.

Interview points:

- The offline metric should match the online or product goal as much as possible.
- Accuracy can hide poor performance on minority or high-impact classes.
- Binary threshold tuning can improve F1 beyond raw argmax defaults.

Production extension:

- Tune the classification threshold on validation data.
- Track confusion matrix, precision, recall, ROC-AUC, and PR-AUC.
- Slice metrics by keyword, location availability, tweet length, and language.

## Prediction and Submission Pipeline

`predict.py` loads the saved model and tokenizer from the model directory:

```python
AutoTokenizer.from_pretrained(model_dir)
AutoModelForSequenceClassification.from_pretrained(model_dir)
```

That is the right inference pattern because the trained model directory contains both the model weights and tokenizer configuration.

The script then:

- Loads `test.csv`.
- Tokenizes in batches.
- Runs inference under `torch.no_grad()`.
- Uses CUDA if available.
- Writes `outputs/submission.csv`.

Interview points:

- Inference should be batched for throughput.
- The model should be put in `eval()` mode.
- No gradients should be computed during inference.
- Output schema should be deterministic and match the consumer contract.

Production extension:

- Add online serving with FastAPI, TorchServe, BentoML, or Hugging Face Inference Endpoints.
- Add batch scoring jobs for offline use cases.
- Emit prediction metadata: model version, data version, timestamp, and threshold.

## Compatibility Handling

The code handles Hugging Face API changes:

```python
if "eval_strategy" in inspect.signature(TrainingArguments).parameters:
    kwargs["eval_strategy"] = "epoch"
else:
    kwargs["evaluation_strategy"] = "epoch"
```

It also supports both `processing_class` and older `tokenizer` arguments in `Trainer`.

Interview points:

- ML dependencies change quickly.
- Production systems need dependency pinning and compatibility testing.
- Compatibility shims reduce breakage but should not replace proper version management.

Production extension:

- Pin exact versions for production.
- Use lockfiles.
- Add a smoke test that imports the package and constructs `TrainingArguments`.
- Build Docker images with known-good dependency versions.

## Reproducibility

The implementation uses:

```python
set_seed(args.seed)
random_state=args.seed
```

This improves reproducibility for splitting and training.

Interview points:

- Exact reproducibility is hard with GPUs, distributed training, and nondeterministic kernels.
- Good reproducibility means tracking enough metadata to explain and rerun an experiment.
- Seeds help but are not the whole story.

Production extension:

- Log Git commit, dependency versions, dataset checksum, hyperparameters, seed, and hardware.
- Save model cards and evaluation artifacts.
- Use deterministic settings if the cost is acceptable.

## Model Registry and Hugging Face Hub

The training script supports:

```bash
--hub-model-id your-name/model-name --push-to-hub
```

This turns the trained model into a shareable artifact on the Hugging Face Hub.

Interview points:

- A model registry stores versioned model artifacts and metadata.
- Promotion workflows move models from experimentation to staging to production.
- Model artifacts should include weights, tokenizer, config, metrics, and documentation.

Production extension:

- Use Hugging Face Hub, MLflow Model Registry, SageMaker Model Registry, Vertex AI Model Registry, or an internal registry.
- Add approval gates before production deployment.
- Store model cards with intended use, limitations, metrics, and training data summary.

## Scaling Path

This project starts as a local single-machine workflow. A scalable ML infra path would look like:

1. Local experiment using this repo.
2. Reproducible Docker image.
3. CI checks for linting, unit tests, and data schema tests.
4. Scheduled or triggered training job on GPU infrastructure.
5. Experiment tracking and checkpoint storage.
6. Model registry publication.
7. Batch or online inference deployment.
8. Monitoring for latency, errors, data drift, prediction drift, and quality.

Good interview phrase:

> I would first make the local training path deterministic and observable, then lift it into a job runner with versioned inputs and outputs.

## Failure Modes to Discuss

Data failures:

- Missing columns.
- Bad labels.
- Empty text.
- Train/test schema mismatch.
- Distribution shift from Kaggle train data to real-world tweets.

Training failures:

- Dependency incompatibility.
- Out-of-memory errors from large checkpoints or batch sizes.
- Overfitting on a small dataset.
- Validation leakage through duplicate or near-duplicate tweets.

Inference failures:

- Using the wrong tokenizer.
- Serving a different model version than expected.
- Batch size too high for memory.
- Output file has wrong columns or row order.

Operational failures:

- No model version tracking.
- No monitoring.
- No rollback path.
- Credentials embedded in code.
- Unclear owner for retraining or deployment.

## High-Value Improvements

If you want to turn this into a stronger interview artifact, prioritize:

1. Add tests for CSV validation and prediction output schema.
2. Add threshold tuning for F1.
3. Add experiment tracking with MLflow or W&B.
4. Add a Dockerfile.
5. Add a GitHub Actions workflow for import and unit tests.
6. Add a small FastAPI inference service.
7. Add a model card template.
8. Add data drift checks for production-like monitoring.

## Possible Interview Questions and Strong Answers

**Why use F1 instead of accuracy?**

Because the task cares about balancing false alarms and missed disasters. Accuracy can look good when one class dominates, while F1 forces us to care about both precision and recall.

**Why use a pretrained transformer?**

The dataset is small, so training a language model from scratch would be inefficient and likely worse. A pretrained transformer already encodes general language patterns, and fine-tuning adapts it to the disaster classification task.

**Why use `AutoTokenizer` and `AutoModelForSequenceClassification`?**

They let the checkpoint define the right architecture and tokenizer. That makes swapping models easier while keeping the training code stable.

**What would you monitor in production?**

Latency, error rate, request volume, input text length, tokenization failures, prediction distribution, confidence distribution, drift indicators, and delayed labels if available.

**How would you make this reproducible?**

Version the dataset, code, dependencies, hyperparameters, seed, model checkpoint, tokenizer, and evaluation artifacts. Then run training in a pinned environment such as a Docker image.

**How would you scale training?**

Start with a single GPU, then use Hugging Face Accelerate or managed distributed training if the dataset or model grows. Persist checkpoints to object storage and track experiments centrally.

**How would you deploy it?**

Package the saved Hugging Face model and tokenizer behind a small service or deploy it through a managed inference platform. Use versioned deployments, health checks, canaries, and rollback.

## Whiteboard Architecture

```text
Kaggle CSVs
    |
    v
Data validation and split
    |
    v
Hugging Face DatasetDict
    |
    v
Tokenizer + dynamic padding
    |
    v
Pretrained transformer fine-tuning
    |
    v
Validation metrics and best checkpoint
    |
    v
Saved model + tokenizer
    |
    v
Batch inference
    |
    v
Kaggle submission CSV
```

Production version:

```text
Data source -> Validation -> Feature/data registry -> Training job
    -> Experiment tracker -> Model registry -> Deployment
    -> Monitoring -> Feedback labels -> Retraining trigger
```

## Hugging Face Concepts to Review

- `AutoTokenizer`
- `AutoModelForSequenceClassification`
- `Trainer`
- `TrainingArguments`
- `DataCollatorWithPadding`
- `Dataset.map`
- `DatasetDict`
- Model Hub repositories
- Model cards
- Accelerate for distributed and hardware-aware training

## Talking About Tradeoffs

Use this framing in interviews:

- Baseline speed: DistilBERT is quick and cheap.
- Quality path: DeBERTa or BERTweet may improve F1.
- Infra path: version data, model, tokenizer, metrics, and environment.
- Serving path: batch inference for Kaggle; online inference for production.
- Reliability path: validate schemas, monitor drift, support rollback.

The core idea: this implementation is intentionally small, but it has the same bones as a production ML workflow.
