"""Compare three text classifiers on a shared, grouped split."""

import argparse
import copy
import json
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from preprocessing import clean_text
from train_rnn_cnn_ensemble import (
    CNNClassifier,
    build_vocabulary,
    encode_texts,
)

SEED = 42
CLASS_NAMES = ["clickbait", "spam"]
CHECKPOINT = "cointegrated/rubert-tiny2"
REVISION = "e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae"
BATCH_SIZE = 64
MAX_BERT_LENGTH = 48
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_splits(path):
    data = pd.read_csv(path, keep_default_na=False)
    data["clean_text"] = data["text"].map(clean_text)
    data["target"] = data["label"].map(CLASS_NAMES.index)
    # The generator records every deliberate label flip.
    data["target"] ^= data["is_label_flipped"].astype(int)
    splitter = StratifiedGroupKFold(
        n_splits=20, shuffle=True, random_state=SEED
    )
    fold_ids = np.empty(len(data), dtype=int)
    for fold, (_, indices) in enumerate(
        splitter.split(data, data["target"], groups=data["clean_text"])
    ):
        fold_ids[indices] = fold

    splits = (
        data[fold_ids >= 6],
        data[(fold_ids >= 3) & (fold_ids < 6)],
        data[fold_ids < 3],
    )
    assert (
        sum(part["clean_text"].nunique() for part in splits)
        == data["clean_text"].nunique()
    )
    return splits


def evaluate(targets, probabilities):
    predictions = (probabilities > 0.5).astype(int)
    precision, recall, _ = precision_recall_curve(targets, probabilities)
    return {
        "accuracy": float(accuracy_score(targets, predictions)),
        "macro_f1": float(f1_score(targets, predictions, average="macro")),
        "weighted_f1": float(
            f1_score(targets, predictions, average="weighted")
        ),
        "pr_auc": float(auc(recall, precision)),
        "roc_auc": float(roc_auc_score(targets, probabilities)),
        "matrix": confusion_matrix(
            targets, predictions, labels=[0, 1]
        ).tolist(),
    }


def fit_classical(train, val):
    best_model, best_score = None, -1.0
    for regularization in (0.5, 1.0, 5.0):
        model = make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.95),
            LogisticRegression(C=regularization, max_iter=1000),
        )
        model.fit(train["clean_text"], train["target"])
        scores = evaluate(
            val["target"], model.predict_proba(val["clean_text"])[:, 1]
        )
        if scores["macro_f1"] > best_score:
            best_model, best_score = model, scores["macro_f1"]
    return best_model, {
        "C": best_model.named_steps["logisticregression"].C,
    }


def make_loader(inputs, targets, shuffle=False):
    return DataLoader(
        TensorDataset(
            *inputs, torch.tensor(targets.to_numpy(), dtype=torch.long)
        ),
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        generator=torch.Generator().manual_seed(SEED),
    )


def predict_neural(model, loader, forward):
    model.eval()
    probabilities = []
    with torch.inference_mode():
        for *inputs, _ in loader:
            logits = forward(model, *(input_.to(DEVICE) for input_ in inputs))
            probabilities.append(logits.softmax(dim=1)[:, 1].cpu().numpy())
    return np.concatenate(probabilities)


def fit_neural(
    name, model, forward, train_loader, val_loader, val_targets, lr, epochs
):
    model.to(DEVICE)
    optimizer = torch.optim.AdamW(
        (
            parameter
            for parameter in model.parameters()
            if parameter.requires_grad
        ),
        lr=lr,
    )
    loss_fn = nn.CrossEntropyLoss()
    best_epoch, best_score, best_state = 0, -1.0, None
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        for *inputs, targets in train_loader:
            optimizer.zero_grad()
            logits = forward(model, *(input_.to(DEVICE) for input_ in inputs))
            loss_fn(logits, targets.to(DEVICE)).backward()
            optimizer.step()

        scores = evaluate(
            val_targets, predict_neural(model, val_loader, forward)
        )
        score = scores["macro_f1"]
        history.append(score)
        print(f"{name}, epoch {epoch}: val macro-F1 = {score:.4f}", flush=True)
        if score > best_score:
            best_epoch, best_score = epoch, score
            best_state = copy.deepcopy(model.state_dict())
        if epoch - best_epoch >= 2:
            break
    model.load_state_dict(best_state)
    return {
        "learning_rate": lr,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "val_macro_f1_by_epoch": history,
    }


def cnn_forward(model, inputs):
    return model(inputs)


def tune_neural(name, build_model, forward, loader, train, val, rates, epochs):
    best_model, best_settings, best_score = None, None, -1.0
    trials = []
    for rate in rates:
        torch.manual_seed(SEED)
        model = build_model()
        settings = fit_neural(
            name,
            model,
            forward,
            loader(train, True),
            loader(val),
            val["target"],
            lr=rate,
            epochs=epochs,
        )
        score = max(settings["val_macro_f1_by_epoch"])
        trials.append({"learning_rate": rate, "val_macro_f1": score})
        if score > best_score:
            best_model, best_settings, best_score = model, settings, score
    best_settings["trials"] = trials
    return best_model, best_settings


def train_cnn(train, val):
    vocabulary = build_vocabulary(train["clean_text"])

    def build_model():
        return CNNClassifier(len(vocabulary), embed_dim=64, n_filters=64)

    def loader(part, shuffle=False):
        inputs = encode_texts(part["clean_text"], vocabulary)
        return make_loader((inputs,), part["target"], shuffle)

    model, settings = tune_neural(
        "CNN",
        build_model,
        cnn_forward,
        loader,
        train,
        val,
        rates=(0.001, 0.0005),
        epochs=8,
    )
    return model, vocabulary, loader, settings


def bert_forward(model, input_ids, attention_mask):
    return model(input_ids=input_ids, attention_mask=attention_mask).logits


def train_bert(train, val):
    tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT, revision=REVISION)

    def build_model():
        model = AutoModelForSequenceClassification.from_pretrained(
            CHECKPOINT,
            revision=REVISION,
            num_labels=2,
            id2label=dict(enumerate(CLASS_NAMES)),
        )
        model.base_model.embeddings.requires_grad_(False)
        for layer in model.base_model.encoder.layer[:-1]:
            layer.requires_grad_(False)
        return model

    def loader(part, shuffle=False):
        inputs = tokenizer(
            part["text"].tolist(),
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=MAX_BERT_LENGTH,
        )
        tensors = (inputs["input_ids"], inputs["attention_mask"])
        return make_loader(tensors, part["target"], shuffle)

    model, settings = tune_neural(
        "RuBERT-tiny2",
        build_model,
        bert_forward,
        loader,
        train,
        val,
        rates=(0.0003, 0.0001),
        epochs=5,
    )
    settings.update(
        checkpoint=CHECKPOINT,
        revision=REVISION,
        trainable_parameters=[
            name
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        ],
    )
    return model, tokenizer, loader, settings


def add_voice_examples(train, val, test, path):
    voices = pd.read_csv(path, keep_default_na=False)
    if not voices["source_index"].isin(train.index).all():
        raise ValueError("Voice examples must come from the training split.")
    voices["target"] = voices["label"].map(CLASS_NAMES.index)
    if (
        voices["target"]
        != train.loc[voices["source_index"], "target"].to_numpy()
    ).any():
        raise ValueError("Voice labels must match their source messages.")
    voices["clean_text"] = voices["text"].map(clean_text)
    heldout = pd.concat([val["clean_text"], test["clean_text"]])
    if voices["clean_text"].isin(heldout).any():
        raise ValueError("A voice example matches a held-out text.")
    return pd.concat([train, voices], ignore_index=True), voices


def train_all(data_path, output, source_commit, augmentation_path):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    train, val, test = load_splits(data_path)
    split_counts = {
        split: {
            name: int((part["target"] == index).sum())
            for index, name in enumerate(CLASS_NAMES)
        }
        for split, part in zip(("train", "val", "test"), (train, val, test))
    }
    train, voices = add_voice_examples(train, val, test, augmentation_path)
    print(split_counts, flush=True)
    classical, classical_settings = fit_classical(train, val)
    cnn, vocabulary, cnn_loader, cnn_settings = train_cnn(train, val)
    bert, tokenizer, bert_loader, bert_settings = train_bert(train, val)

    predictors = {
        "tfidf": lambda part: classical.predict_proba(part["clean_text"])[
            :, 1
        ],
        "cnn": lambda part: predict_neural(cnn, cnn_loader(part), cnn_forward),
        "bert": lambda part: predict_neural(
            bert, bert_loader(part), bert_forward
        ),
    }
    settings = {
        "tfidf": classical_settings,
        "cnn": cnn_settings,
        "bert": bert_settings,
    }
    results = {
        name: {
            "settings": settings[name],
            "val": evaluate(val["target"], predict(val)),
        }
        for name, predict in predictors.items()
    }
    # Within half a point on validation, use the smaller serving model.
    best_score = max(result["val"]["macro_f1"] for result in results.values())
    selected = next(
        name
        for name in predictors
        if results[name]["val"]["macro_f1"] >= best_score - 0.005
    )
    errors = []
    for name, predict in predictors.items():
        probabilities = predict(test)
        results[name]["test"] = evaluate(test["target"], probabilities)
        predicted = (probabilities > 0.5).astype(int)
        for row, prediction in zip(test.itertuples(), predicted):
            if row.target != prediction:
                errors.append(
                    {
                        "model": name,
                        "text": row.text,
                        "expected": CLASS_NAMES[row.target],
                        "predicted": CLASS_NAMES[prediction],
                    }
                )

    output.mkdir(parents=True, exist_ok=True)
    if selected == "tfidf":
        joblib.dump(classical, output / "text_model.joblib", compress=3)
    elif selected == "cnn":
        torch.save(
            {"state": cnn.cpu().state_dict(), "vocabulary": vocabulary},
            output / "text_cnn.pt",
        )
    else:
        bert.save_pretrained(output / "text_bert")
        tokenizer.save_pretrained(output / "text_bert")

    summary = {
        "source_commit": source_commit,
        "device": str(DEVICE),
        "class_names": CLASS_NAMES,
        "positive_class": "spam",
        "splits": split_counts,
        "voice_augmentation": {
            name: int((voices["target"] == index).sum())
            for index, name in enumerate(CLASS_NAMES)
        },
        "selected": selected,
        "models": results,
    }
    (output / "final_metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    pd.DataFrame(
        errors, columns=["model", "text", "expected", "predicted"]
    ).to_csv(output / "final_errors.csv", index=False, encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/dataset.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/final"))
    parser.add_argument("--source-commit", required=True)
    parser.add_argument(
        "--augmentation",
        type=Path,
        default=Path("data/voice_augmentation.csv"),
    )
    args = parser.parse_args()
    print(
        train_all(
            args.data, args.output, args.source_commit, args.augmentation
        )
    )
