"""Download versioned source files and prepare a deduplicated split."""
import re
import shutil
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from urllib.request import urlopen

import pyarrow.parquet as parquet

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".cache"
DATA_REPO = "lmassaron/FinancialPhraseBank"
DATA_REV = "06d8ade1cdb9050fa4e7cce7841054fc6eacf7ba"
BERT_REPO = "google/bert_uncased_L-2_H-128_A-2"
BERT_REV = "30b0a37ccaaa32f332884b96992754e246e48c5f"
LABELS = ("negative", "neutral", "positive")


def fetch(repository, revision, files, folder, *, dataset=False):
    folder.mkdir(parents=True, exist_ok=True)
    prefix = "datasets/" if dataset else ""
    for filename in files:
        target = folder / Path(filename).name
        if target.exists():
            continue
        temporary = target.with_suffix(target.suffix + ".part")
        url = f"https://huggingface.co/{prefix}{repository}/resolve/{revision}/{filename}"
        with urlopen(url, timeout=90) as response, temporary.open("wb") as output:
            shutil.copyfileobj(response, output)
        temporary.replace(target)
    return folder


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def tokenize(text):
    return re.findall(r"[a-z]+|\d+(?:[.,]\d+)*|[^\w\s]", normalize(text))


def load_splits():
    """Keep the publisher split, dropping conflicts and normalized duplicates."""
    names = ("train", "validation", "test")
    files = [f"data/{name}-00000-of-00001.parquet" for name in names]
    folder = fetch(DATA_REPO, DATA_REV, files, CACHE / "phrasebank", dataset=True)
    raw = {
        name: parquet.read_table(folder / Path(path).name, columns=["sentence", "sentiment"]).to_pylist()
        for name, path in zip(names, files)
    }
    labels_by_sentence = defaultdict(set)
    for rows in raw.values():
        for row in rows:
            labels_by_sentence[normalize(row["sentence"])].add(row["sentiment"])

    splits = {}
    seen = set()
    for name in names:
        texts, labels = [], []
        for row in raw[name]:
            key = normalize(row["sentence"])
            if not key or key in seen or len(labels_by_sentence[key]) != 1:
                continue
            seen.add(key)
            texts.append(row["sentence"])
            labels.append(LABELS.index(row["sentiment"]))
        splits[name] = (texts, labels)

    counts = {
        name: {
            "raw": len(raw[name]),
            "kept": len(splits[name][0]),
            "labels": dict(Counter(LABELS[index] for index in splits[name][1])),
        }
        for name in names
    }
    return splits, counts


def bert_source():
    return fetch(
        BERT_REPO, BERT_REV, ("config.json", "vocab.txt", "model.safetensors"),
        CACHE / "bert-tiny",
    )
