# Results

| System | ROUGE-1 | ROUGE-2 | ROUGE-Lsum | BERTScore | Words | Novel bigrams % | SummaC | SummaC flagged % | Faithful / minor / major % (annotator A) | Faithful / minor / major % (annotator B) |
|---|---|---|---|---|---|---|---|---|---|---|
| Lead-7 | 37.61 | 13.07 | 34.09 | 2.36 | 220.9 | 0.01 | 0.9421 | 0.5 | – | – |
| TF-IDF | 39.88 | 15.33 | 35.66 | 5.33 | 292.8 | 1.79 | 0.9076 | 1.0 | – | – |
| BiLSTM (extractive) | 48.14 | 22.1 | 43.97 | 17.14 | 248.99 | 1.48 | 0.9086 | 0.0 | 70 / 30 / 0 | 55 / 45 / 0 |
| LED (abstractive) | 42.66 | 16.7 | 37.55 | 14.31 | 172.25 | 12.96 | 0.7174 | 7.5 | 5 / 25 / 70 | 5 / 25 / 70 |
| Oracle (upper bound) | 62.23 | 35.91 | 57.37 | 31.43 | 203.82 | 1.96 | 0.9106 | 0.5 | – | – |

ROUGE, BERTScore (rescaled F1 × 100) and length on 500 test articles; SummaC-ZS on 200. Flagged = at least one summary sentence scores below 0.

Manual faithfulness labels: 20 articles × 2 systems, blind to system. Inter-annotator agreement 82.5%, Cohen's κ = 0.738 (before adjudication).
