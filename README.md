# Financial News Sentiment Analysis

Yuqian Zhou · APANPS5910 · Applied Deep Learning and AI · Fall 2026

How well do a lexical baseline, a recurrent neural network, and a pretrained Transformer classify the investor-oriented sentiment of a financial news sentence? How do their predictions change when small edits reverse the sentence's financial implication?

## Run the project

Install Python 3.11 or 3.12 and [uv](https://docs.astral.sh/uv/getting-started/installation/). From the repository root:

```bash
uv sync --locked
uv run --locked train.py
uv run --locked app.py
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). The training step creates local model checkpoints on a fresh GitHub checkout. If you have the course ZIP with checkpoints already present, you can start the demo immediately after setup.

Select **Analyze sentiment** with the two prefilled sentences and **All three models** to see the effect of reversing “EUR 12 million compared with EUR 8 million.” You can edit both sentences, or clear the comparison field to classify a single sentence. The [recorded evaluation](results/README.md) includes the results for all nine challenge pairs.

## Reproduce training and evaluation

```bash
uv run --locked train.py
uv run --locked visualize.py
```

Training downloads the pinned dataset splits and pretrained BERT weights to an ignored local cache. CPU execution is sufficient. The default seed is 42 and the default PyTorch thread count is four. Both neural models use cross-entropy and AdamW. The BiLSTM runs for ten epochs, and BERT-Tiny runs for six. The best validation macro-F1 determines the saved epoch. The sparse baseline also selects its class-weight setting on validation macro-F1.

The training command regenerates the checkpoints and `results/metrics.json`. The visualization command makes the [test confusion matrices](results/confusion_matrices.png) and [validation curves](results/validation_curves.png). Rows in the confusion matrices represent true labels. The challenge results record a prediction and the three scores for each case. A pair is counted correct when both sentences receive their intended label.

## Code map

| File | Purpose |
|---|---|
| `data.py` | Fetch pinned inputs, normalize text for duplicate checks, preserve source splits |
| `models.py` | BiLSTM, tokenization and shared inference code |
| `train.py` | Fit all three models, select with validation macro-F1 and evaluate on test data |
| `challenge.csv` | Eighteen synthetic sentences in nine pairs, with intended labels |
| `visualize.py` | Plot the recorded evaluation and model selection results |
| `app.py` | Local Flask text entry and classification interface |

TF-IDF and the BiLSTM vocabulary are fitted using the training split only. The challenge cases were defined before the main training run and serve as a small qualitative diagnostic. The cases and intended labels were AI-assisted and have no independent annotation. The demo shows uncalibrated multiclass probabilities. The task is text classification under a dataset labeling scheme.

## Data and references

- Malo, P., Sinha, A., Korhonen, P., Wallenius, J., & Takala, P. (2014). *Good debt or bad debt: Detecting semantic orientations in economic texts*. Journal of the Association for Information Science and Technology, 65(4), 782–796. [DOI](https://doi.org/10.1002/asi.23062).
- Financial PhraseBank. [Hugging Face mirror · CC BY-NC-SA 4.0](https://huggingface.co/datasets/lmassaron/FinancialPhraseBank/tree/06d8ade1cdb9050fa4e7cce7841054fc6eacf7ba). The full input dataset is fetched at runtime.
- Turc, I., Chang, M.-W., Lee, K., & Toutanova, K. (2019). *Well-Read Students Learn Better: On the Importance of Pre-training Compact Models*. [arXiv:1908.08962](https://arxiv.org/abs/1908.08962). [Google compact BERT checkpoint · Apache 2.0](https://huggingface.co/google/bert_uncased_L-2_H-128_A-2/tree/30b0a37ccaaa32f332884b96992754e246e48c5f).
- Araci, D. (2019). *FinBERT: Financial Sentiment Analysis with Pre-trained Language Models*. Related work. [arXiv:1908.10063](https://arxiv.org/abs/1908.10063).

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for source attribution. The ZIP is prepared for the course's noncommercial submission workflow.
