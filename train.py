"""Train all models and compare them on the same held-out inputs."""
import argparse
import copy
import csv
import json
import random

import joblib
import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from torch import nn
from torch.utils.data import DataLoader

from data import LABELS, ROOT, bert_source, load_splits
from models import (
    CHECKPOINTS, MODEL_NAMES, SentimentLSTM, bert_predictor, build_vocab, encode_bert,
    encode_lstm, load_bert, lstm_predictor,
)

RESULTS = ROOT / "results"


def run_epochs(model, train, valid, optimizer, *, epochs, seed):
    inputs, targets = train
    validation_inputs, validation_targets = valid
    targets = torch.tensor(targets, dtype=torch.long)
    sample_loader = DataLoader(range(len(targets)), batch_size=32, shuffle=True,
                               generator=torch.Generator().manual_seed(seed))
    criterion = nn.CrossEntropyLoss()
    best_score = -1
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        accumulated_loss = 0.0
        for index in sample_loader:
            batch = {key: tensor[index] for key, tensor in inputs.items()}
            optimizer.zero_grad()
            logits = get_logits(model, batch)
            loss = criterion(logits, targets[index])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            accumulated_loss += loss.item() * len(index)

        model.eval()
        with torch.inference_mode():
            predicted = [
                get_logits(model, {key: tensor[start:start + 64]
                                   for key, tensor in validation_inputs.items()}).argmax(dim=-1)
                for start in range(0, len(validation_targets), 64)
            ]
        score = f1_score(validation_targets, torch.cat(predicted).numpy(), average="macro")
        history.append({"epoch": epoch, "loss": accumulated_loss / len(targets),
                        "validation_macro_f1": score})
        print(f"  epoch {epoch:2d} | loss {history[-1]['loss']:.4f} | val macro-F1 {score:.4f}", flush=True)
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return {"best_epoch": best_epoch, "epochs": history}


def get_logits(model, batch):
    output = model(**batch)
    return output if isinstance(output, torch.Tensor) else output.logits


def fit_tfidf(train, valid):
    trials = []
    best_score = -1
    for weight in (None, "balanced"):
        pipe = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                             LogisticRegression(C=4.0, class_weight=weight, max_iter=1000))
        pipe.fit(*train)
        score = f1_score(valid[1], pipe.predict(valid[0]), average="macro")
        trials.append({"class_weight": weight, "validation_macro_f1": score})
        if score > best_score:
            winner, best_score, best_weight = pipe, score, weight
    joblib.dump(winner, CHECKPOINTS / "tfidf.joblib")
    return winner.predict_proba, {"selected_class_weight": best_weight, "trials": trials}


def fit_lstm(train, valid, seed, epochs):
    vocab = build_vocab(train[0])
    model = SentimentLSTM(len(vocab) + 2)
    record = run_epochs(model, (encode_lstm(train[0], vocab), train[1]),
                        (encode_lstm(valid[0], vocab), valid[1]),
                        torch.optim.AdamW(model.parameters(), lr=0.003), epochs=epochs, seed=seed)
    torch.save({"state": model.state_dict(), "vocab": vocab}, CHECKPOINTS / "lstm.pt")
    return lstm_predictor(model, vocab), record


def fit_bert(train, valid, seed, epochs):
    model, tokenizer = load_bert(bert_source())
    record = run_epochs(model, (encode_bert(train[0], tokenizer), train[1]),
                        (encode_bert(valid[0], tokenizer), valid[1]),
                        torch.optim.AdamW(model.parameters(), lr=5e-5), epochs=epochs, seed=seed)
    model.save_pretrained(CHECKPOINTS / "bert")
    tokenizer.save_pretrained(CHECKPOINTS / "bert")
    return bert_predictor(model, tokenizer), record


def read_challenge():
    with (ROOT / "challenge.csv").open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def evaluate(predict, test, challenge):
    test_prob = np.concatenate([predict(test[0][i:i + 64]) for i in range(0, len(test[0]), 64)])
    test_pred = test_prob.argmax(axis=1)
    indices = list(range(len(LABELS)))
    report = classification_report(test[1], test_pred, labels=indices, target_names=LABELS,
                                   zero_division=0, output_dict=True)
    challenge_prob = predict([case["sentence"] for case in challenge])
    cases = [
        {**case, "prediction": LABELS[int(scores.argmax())],
         "scores": {label: float(score) for label, score in zip(LABELS, scores)}}
        for case, scores in zip(challenge, challenge_prob)
    ]
    categories = {}
    for category in sorted({case["category"] for case in cases}):
        selected = [case for case in cases if case["category"] == category]
        categories[category] = {
            "correct": sum(case["prediction"] == case["expected"] for case in selected),
            "total": len(selected),
        }
    pairs = sorted({case["pair"] for case in cases})
    return {
        "accuracy": accuracy_score(test[1], test_pred),
        "macro_f1": report["macro avg"]["f1-score"],
        "class_report": report,
        "confusion_matrix": confusion_matrix(test[1], test_pred, labels=indices).tolist(),
        "challenge_correct": sum(case["prediction"] == case["expected"] for case in cases),
        "challenge_total": len(cases),
        "challenge_pairs_correct": sum(
            all(case["prediction"] == case["expected"] for case in cases if case["pair"] == pair)
            for pair in pairs
        ),
        "challenge_pairs_total": len(pairs),
        "challenge_categories": categories,
        "challenge_predictions": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--lstm-epochs", type=int, default=10)
    parser.add_argument("--bert-epochs", type=int, default=6)
    settings = parser.parse_args()
    if min(settings.threads, settings.lstm_epochs, settings.bert_epochs) < 1:
        parser.error("Thread and epoch counts must be positive.")
    torch.set_num_threads(settings.threads)
    torch.use_deterministic_algorithms(True)
    CHECKPOINTS.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    splits, counts = load_splits()
    train, valid, test = (splits[name] for name in ("train", "validation", "test"))
    challenge = read_challenge()
    report = {"settings": vars(settings), "labels": LABELS, "data": counts,
              "majority_baseline": {"accuracy": test[1].count(1) / len(test[1])}, "models": {}}

    for slug, fitter in (
        ("tfidf", lambda: fit_tfidf(train, valid)),
        ("lstm", lambda: fit_lstm(train, valid, settings.seed, settings.lstm_epochs)),
        ("bert", lambda: fit_bert(train, valid, settings.seed, settings.bert_epochs)),
    ):
        random.seed(settings.seed)
        np.random.seed(settings.seed)
        torch.manual_seed(settings.seed)
        print(MODEL_NAMES[slug], flush=True)
        predictor, history = fitter()
        report["models"][slug] = {"training": history, **evaluate(predictor, test, challenge)}
        metrics = report["models"][slug]
        print(f"  test accuracy {metrics['accuracy']:.4f} | macro-F1 {metrics['macro_f1']:.4f}", flush=True)

    (RESULTS / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
