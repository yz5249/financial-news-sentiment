"""Text encoders and checkpoint loading for training and the demo."""
from collections import Counter

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
from transformers import BertForSequenceClassification, BertTokenizerFast

from data import LABELS, ROOT, tokenize

CHECKPOINTS = ROOT / "checkpoints"
MODEL_NAMES = {"tfidf": "TF-IDF + logistic regression", "lstm": "BiLSTM", "bert": "BERT-Tiny"}
LSTM_LENGTH = 64
BERT_LENGTH = 96


def build_vocab(texts):
    counts = Counter(token for text in texts for token in tokenize(text))
    return {
        token: index for index, token in enumerate(
            sorted(token for token, count in counts.items() if count >= 2), start=2
        )
    }


def encode_lstm(texts, vocab):
    sequences = [[vocab.get(token, 1) for token in tokenize(text)[:LSTM_LENGTH]] or [1]
                 for text in texts]
    return {
        "tokens": torch.tensor([tokens + [0] * (LSTM_LENGTH - len(tokens)) for tokens in sequences]),
        "lengths": torch.tensor([len(tokens) for tokens in sequences]),
    }


def encode_bert(texts, tokenizer):
    return dict(tokenizer(texts, padding="max_length", max_length=BERT_LENGTH,
                          truncation=True, return_tensors="pt"))


class SentimentLSTM(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, 96, padding_idx=0)
        self.lstm = nn.LSTM(96, 64, batch_first=True, bidirectional=True)
        self.classifier = nn.Sequential(nn.Dropout(0.25), nn.Linear(128, len(LABELS)))

    def forward(self, tokens, lengths):
        embedded = self.embedding(tokens[:, :lengths.max().item()])
        packed = pack_padded_sequence(embedded, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (hidden, _) = self.lstm(packed)
        return self.classifier(torch.cat((hidden[-2], hidden[-1]), dim=1))


def lstm_predictor(model, vocab):
    model.eval()

    @torch.inference_mode()
    def predict(texts):
        return model(**encode_lstm(texts, vocab)).softmax(dim=-1).numpy()

    return predict


def bert_predictor(model, tokenizer):
    model.eval()

    @torch.inference_mode()
    def predict(texts):
        return model(**encode_bert(texts, tokenizer)).logits.softmax(dim=-1).numpy()

    return predict


def load_bert(folder):
    if not (folder / "config.json").is_file():
        raise FileNotFoundError(f"Missing local BERT configuration in {folder}")
    tokenizer = BertTokenizerFast.from_pretrained(folder, local_files_only=True)
    model = BertForSequenceClassification.from_pretrained(
        folder, local_files_only=True, num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)), label2id={label: i for i, label in enumerate(LABELS)},
    )
    return model, tokenizer
