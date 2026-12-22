# Third-party sources

Financial PhraseBank was created by Pekka Malo, Ankur Sinha, Pekka Korhonen, Jyrki Wallenius, and Pasi Takala. The dataset is obtained from the [versioned lmassaron/FinancialPhraseBank mirror](https://huggingface.co/datasets/lmassaron/FinancialPhraseBank/tree/06d8ade1cdb9050fa4e7cce7841054fc6eacf7ba), which lists [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). This project loads the publisher splits, removes text duplicates and conflicting labels, and trains three models for course evaluation. The archive excludes the raw data. Original work is cited in the README.

The BERT checkpoint is initialized from [Google's compact uncased BERT](https://huggingface.co/google/bert_uncased_L-2_H-128_A-2/tree/30b0a37ccaaa32f332884b96992754e246e48c5f), distributed under [Apache License 2.0](licenses/Apache-2.0.txt). The submitted weights have been modified by adding a three-class head and fine-tuning on Financial PhraseBank.
