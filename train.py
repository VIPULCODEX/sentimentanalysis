"""
=============================================================
  IMDB Sentiment Analysis — Fine-tune DistilBERT & Push to Hub
=============================================================
  Model  : distilbert-base-uncased
  Dataset: IMDB (50k reviews, auto-downloaded from HuggingFace)
  Task   : Binary Sequence Classification (pos / neg)
  Output : Pushes trained model + tokenizer to your HF Hub repo
=============================================================
"""

import os
import sys
import json
import logging
from datetime import datetime

import numpy as np
import evaluate
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
)
from huggingface_hub import HfApi, whoami

# ─────────────────────────────────────────────
#  CONFIGURATION  — edit these if needed
# ─────────────────────────────────────────────
BASE_MODEL      = "distilbert-base-uncased"
NUM_LABELS      = 2
NUM_EPOCHS      = 2          # increase to 3–5 for higher accuracy
BATCH_SIZE      = 16         # lower to 8 if you run out of GPU memory
MAX_LENGTH      = 512        # max token length
LEARNING_RATE   = 2e-5
WEIGHT_DECAY    = 0.01
OUTPUT_DIR      = "./imdb-distilbert-output"
REPO_NAME       = "distilbert-imdb-sentiment"   # HF Hub repo name
# ─────────────────────────────────────────────

logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(message)s",
    level=logging.INFO,
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════
#  STEP 0 — Check HF login and resolve full repo id
# ═══════════════════════════════════════════════════════════════
def get_repo_id() -> str:
    try:
        user_info = whoami()
        username = user_info["name"]
        repo_id = f"{username}/{REPO_NAME}"
        log.info(f"✅  Logged in as: {username}")
        log.info(f"📦  Target repo : {repo_id}")
        return repo_id
    except Exception:
        log.error(
            "\n❌  Not logged in to Hugging Face!\n"
            "    Run this in your terminal first:\n"
            "        huggingface-cli login\n"
            "    Then re-run this script.\n"
        )
        sys.exit(1)


# ═══════════════════════════════════════════════════════════════
#  STEP 1 — Load & Tokenize IMDB Dataset
# ═══════════════════════════════════════════════════════════════
def load_and_tokenize(tokenizer):
    log.info("📥  Downloading IMDB dataset from HuggingFace Hub …")
    raw = load_dataset("imdb")          # 25k train / 25k test, auto-cached

    log.info("✂️   Tokenizing dataset …")
    def tokenize_fn(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=MAX_LENGTH,
        )

    tokenized = raw.map(tokenize_fn, batched=True, remove_columns=["text"])
    tokenized = tokenized.rename_column("label", "labels")
    tokenized.set_format("torch")

    log.info(f"    Train size : {len(tokenized['train']):,}")
    log.info(f"    Test  size : {len(tokenized['test']):,}")
    return tokenized


# ═══════════════════════════════════════════════════════════════
#  STEP 2 — Metrics
# ═══════════════════════════════════════════════════════════════
def build_compute_metrics():
    accuracy_metric = evaluate.load("accuracy")
    f1_metric       = evaluate.load("f1")

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        acc   = accuracy_metric.compute(predictions=preds, references=labels)
        f1    = f1_metric.compute(predictions=preds, references=labels, average="binary")
        return {**acc, **f1}

    return compute_metrics


# ═══════════════════════════════════════════════════════════════
#  STEP 3 — Training
# ═══════════════════════════════════════════════════════════════
def train(repo_id: str):
    # — Tokenizer
    log.info(f"🔤  Loading tokenizer: {BASE_MODEL}")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

    # — Dataset
    tokenized = load_and_tokenize(tokenizer)
    collator  = DataCollatorWithPadding(tokenizer=tokenizer)

    # — Model
    log.info(f"🤖  Loading model   : {BASE_MODEL}  (num_labels={NUM_LABELS})")
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL,
        num_labels=NUM_LABELS,
        id2label={0: "NEGATIVE", 1: "POSITIVE"},
        label2id={"NEGATIVE": 0, "POSITIVE": 1},
    )

    # — Training Arguments
    training_args = TrainingArguments(
        output_dir                  = OUTPUT_DIR,
        num_train_epochs            = NUM_EPOCHS,
        per_device_train_batch_size = BATCH_SIZE,
        per_device_eval_batch_size  = BATCH_SIZE,
        learning_rate               = LEARNING_RATE,
        weight_decay                = WEIGHT_DECAY,
        evaluation_strategy         = "epoch",
        save_strategy               = "epoch",
        load_best_model_at_end      = True,
        metric_for_best_model       = "f1",
        greater_is_better           = True,
        logging_dir                 = f"{OUTPUT_DIR}/logs",
        logging_steps               = 200,
        fp16                        = True,     # set False if no CUDA GPU
        push_to_hub                 = True,
        hub_model_id                = repo_id,
        hub_strategy                = "every_save",
        report_to                   = "none",   # change to "tensorboard" if desired
    )

    # — Trainer
    trainer = Trainer(
        model             = model,
        args              = training_args,
        train_dataset     = tokenized["train"],
        eval_dataset      = tokenized["test"],
        tokenizer         = tokenizer,
        data_collator     = collator,
        compute_metrics   = build_compute_metrics(),
        callbacks         = [EarlyStoppingCallback(early_stopping_patience=2)],
    )

    # — Train
    log.info("🚀  Starting training …")
    log.info(f"    Epochs      : {NUM_EPOCHS}")
    log.info(f"    Batch size  : {BATCH_SIZE}")
    log.info(f"    Max length  : {MAX_LENGTH} tokens")
    log.info(f"    Learning rate: {LEARNING_RATE}\n")

    start = datetime.now()
    trainer.train()
    duration = datetime.now() - start
    log.info(f"\n⏱️   Training finished in {duration}")

    # — Final Evaluation
    log.info("\n📊  Running final evaluation on test set …")
    results = trainer.evaluate(tokenized["test"])
    acc = results.get("eval_accuracy", 0) * 100
    f1  = results.get("eval_f1", 0)
    log.info(f"\n{'='*50}")
    log.info(f"  ✅  Test Accuracy : {acc:.2f}%")
    log.info(f"  ✅  Test F1 Score : {f1:.4f}")
    log.info(f"{'='*50}\n")

    # Save results locally
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(f"{OUTPUT_DIR}/eval_results.json", "w") as f:
        json.dump(results, f, indent=2)

    return trainer, tokenizer, results, acc, f1


# ═══════════════════════════════════════════════════════════════
#  STEP 4 — Push to Hugging Face Hub
# ═══════════════════════════════════════════════════════════════
def push_to_hub(trainer, tokenizer, repo_id: str, acc: float, f1: float):
    log.info(f"\n☁️   Pushing model and tokenizer to: {repo_id}")
    trainer.push_to_hub(
        commit_message=(
            f"Fine-tuned DistilBERT on IMDB | "
            f"Acc={acc:.2f}% | F1={f1:.4f}"
        )
    )
    # Also push tokenizer explicitly
    tokenizer.push_to_hub(repo_id)
    log.info(f"\n🎉  Upload complete!")
    log.info(f"    🔗  https://huggingface.co/{repo_id}\n")


# ═══════════════════════════════════════════════════════════════
#  STEP 5 — Write Model Card (README.md on Hub)
# ═══════════════════════════════════════════════════════════════
def push_model_card(repo_id: str, acc: float, f1: float):
    card_content = f"""---
language: en
license: apache-2.0
tags:
  - text-classification
  - sentiment-analysis
  - imdb
  - distilbert
  - pytorch
datasets:
  - imdb
metrics:
  - accuracy
  - f1
model-index:
  - name: {repo_id}
    results:
      - task:
          type: text-classification
          name: Sentiment Analysis
        dataset:
          name: IMDB
          type: imdb
        metrics:
          - type: accuracy
            value: {acc / 100:.4f}
          - type: f1
            value: {f1:.4f}
---

# DistilBERT Fine-tuned on IMDB Sentiment Analysis

This model is a fine-tuned version of [`distilbert-base-uncased`](https://huggingface.co/distilbert-base-uncased)
for **binary sentiment classification** (positive / negative) on the IMDB movie review dataset.

## 📊 Evaluation Results

| Metric   | Score       |
|----------|-------------|
| Accuracy | **{acc:.2f}%**  |
| F1 Score | **{f1:.4f}**   |
| Dataset  | IMDB (25k test samples) |

## 🚀 Usage

### With Pipeline API (recommended)

```python
from transformers import pipeline

classifier = pipeline(
    "text-classification",
    model="{repo_id}"
)

# Positive review
print(classifier("This movie was absolutely fantastic! A must-watch."))
# [{{ 'label': 'POSITIVE', 'score': 0.9987 }}]

# Negative review
print(classifier("Terrible film, complete waste of time."))
# [{{ 'label': 'NEGATIVE', 'score': 0.9972 }}]
```

### Manual Inference

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

tokenizer = AutoTokenizer.from_pretrained("{repo_id}")
model     = AutoModelForSequenceClassification.from_pretrained("{repo_id}")

text   = "This is an amazing film with stellar performances!"
inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
with torch.no_grad():
    logits = model(**inputs).logits

predicted_class = logits.argmax(-1).item()
label = model.config.id2label[predicted_class]
print(f"Sentiment: {{label}}")
```

## 🏋️ Training Details

| Parameter            | Value                    |
|----------------------|--------------------------|
| Base model           | distilbert-base-uncased  |
| Dataset              | IMDB (25k train / 25k test) |
| Epochs               | {NUM_EPOCHS}             |
| Batch size           | {BATCH_SIZE}             |
| Max sequence length  | {MAX_LENGTH}             |
| Learning rate        | {LEARNING_RATE}          |
| Weight decay         | {WEIGHT_DECAY}           |
| Optimizer            | AdamW                    |
| FP16                 | Yes (if CUDA available)  |

## 📁 Dataset

The [IMDB dataset](https://huggingface.co/datasets/imdb) contains 50,000 movie reviews
split evenly between positive and negative sentiment (25k train / 25k test).
"""

    api = HfApi()
    api.upload_file(
        path_or_fileobj=card_content.encode(),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="model",
        commit_message="Add model card",
    )
    log.info("📄  Model card (README.md) pushed to Hub.")


# ═══════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    repo_id = get_repo_id()
    trainer, tokenizer, results, acc, f1 = train(repo_id)
    push_to_hub(trainer, tokenizer, repo_id, acc, f1)
    push_model_card(repo_id, acc, f1)

    log.info("✨  All done! Your model is live on the Hugging Face Hub.")
    log.info(f"    👉  https://huggingface.co/{repo_id}")
