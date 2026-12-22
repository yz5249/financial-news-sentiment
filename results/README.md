# Evaluation results

One CPU run with seed 42 used 3,868 training, 484 validation and 484 test sentences.

| Model | Test accuracy | Test macro-F1 | Challenge correct | Both labels in pair correct |
|---|---:|---:|---:|---:|
| TF-IDF + logistic regression | 77.27% | 0.7136 | 8/18 | 1/9 |
| BiLSTM | 72.11% | 0.6552 | 7/18 | 1/9 |
| BERT-Tiny | 77.27% | 0.7365 | 10/18 | 2/9 |

BERT-Tiny and TF-IDF correctly classified 374 test sentences each. BERT-Tiny retrieved 41 of 61 negative sentences and 93 of 136 positive sentences, compared with 32 and 79, respectively, for TF-IDF. TF-IDF correctly classified 263 of 287 neutral sentences, compared with 240 for BERT-Tiny.

The three models each retained their original label when the two profit figures were reversed in challenge pair N1. BERT-Tiny classified both sentences correctly in two mixed-signal pairs. No model correctly classified both sentences in any of the numerical comparison pairs.

- [Confusion matrices](confusion_matrices.png)
- [Validation curves](validation_curves.png)
- [Full metrics and challenge predictions](metrics.json)
