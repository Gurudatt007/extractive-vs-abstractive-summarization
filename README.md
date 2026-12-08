# Extractive vs. Abstractive Summarization of Biomedical Research Articles

NLP course project. We train and compare two neural approaches to summarizing PubMed
research articles: an **extractive** model (frozen SciBERT sentence embeddings + BiLSTM
sentence ranker) and an **abstractive** model (fine-tuned Longformer Encoder-Decoder, LED).
Both are evaluated on the same test set for summary quality (ROUGE, BERTScore),
conciseness (length, compression, repetition) and factual consistency (SummaC-style
NLI scoring + manual annotation).

| Owner | Approach | Scope |
|---|---|---|
| Santosh | Extractive | SciBERT + BiLSTM, baselines (Lead-k, TF-IDF, oracle), `metrics.py` |
| Gurudatt | Abstractive | LED fine-tuning + decoding, `factuality.py`, `annotation.py` |

## Project structure

```
├── data/
│   ├── test_ids.json          # SHARED: indices of the 500 test articles
│   ├── emb/                   # Santosh: cached SciBERT embeddings (git-ignored)
│   └── oracle/                # Santosh: oracle labels (git-ignored)
├── src/
│   ├── data.py                # Santosh: loading + sentence splitting
│   ├── baselines.py           # Santosh: lead_k, tfidf, oracle
│   ├── extractive/            # Santosh: embed.py, oracle.py, model.py, train.py, predict.py
│   ├── abstractive/           # Gurudatt: common.py, check_gpu.py, train_led.py, generate.py
│   ├── metrics.py             # Santosh: ROUGE, BERTScore, length stats for all systems
│   ├── factuality.py          # Gurudatt: SummaC-ZS for all systems
│   ├── annotation.py          # Gurudatt: blinded manual annotation
│   ├── results_table.py       # Santosh: annotation per system + combined results table
│   └── plots.py               # Santosh: figures for the slides and report
├── checkpoints/               # model weights (git-ignored)
├── outputs/                   # <system>.jsonl, one per system
│   └── sweep/                 # LED decoding experiments
├── annotation/                # created by annotation.py
└── results/                   # metrics.csv, summac.csv, annotation*.csv, results_table.md, figures
```

Each person edits only their own files. Model weights and embeddings are never committed.

## Setup

Python 3.10–3.12 and an NVIDIA GPU (or a Kaggle/Colab notebook).

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate
# Mac/Linux: source .venv/bin/activate

# 1) PyTorch with CUDA (pick your CUDA version at https://pytorch.org/get-started/locally/)
pip install torch --index-url https://download.pytorch.org/whl/cu121

# 2) Everything else
pip install -r requirements.txt
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"

# 3) Check the GPU is visible
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Run every command from the repository root.

## Shared conventions

- **Dataset:** `ccdv/pubmed-summarization`, config `"document"` (fields `article`, `abstract`).
- **Article ID:** integer index in the HF test split.
- **Test set:** 500 articles, `sorted(random.Random(42).sample(range(len(test)), 500))`,
  stored in `data/test_ids.json` (committed). If the file exists, load it; never regenerate it.
- **Training subsets:** `train.shuffle(seed=42).select(range(N))` with N = 10,000 (extractive)
  and N = 8,000 (abstractive). All tuning is done on the validation split, never on test.
- **Output format:** `outputs/<system>.jsonl`, one line per test article:
  `{"id": 1234, "summary": "..."}`. Systems: `lead_k`, `tfidf`, `oracle`, `bilstm`, `led`.
  Extractive summaries keep sentences in article order, joined with `"\n"`.
- **ROUGE:** `rouge-score`, rouge1 / rouge2 / rougeLsum F1 x 100, stemming on. Summaries and
  references are sentence-split the same way (`nltk.sent_tokenize`, joined with `"\n"`).
- **Seed:** 42.

## How to run

### Abstractive (LED)

```bash
# Measure GPU memory and speed
python src/abstractive/check_gpu.py

# Quick pipeline test, then the real training run (8,000 articles, 4,096 input tokens)
python src/abstractive/train_led.py --train_size 200 --val_size 20 --eval_steps 5 --output_dir checkpoints/led-test
python src/abstractive/train_led.py                       # add --resume after an interruption

# Decoding sweep on 100 validation articles
python src/abstractive/generate.py --model_dir checkpoints/led-4096-8000/final \
    --split validation --n 100 --num_beams 4 --length_penalty 2.0 --score \
    --out outputs/sweep/val_b4_lp2.jsonl

# Final test outputs
python src/abstractive/generate.py --model_dir checkpoints/led-4096-8000/final \
    --split test --num_beams 4 --length_penalty 2.0 --out outputs/led.jsonl
```

### Extractive (SciBERT + BiLSTM)

Train/validation subsets are the first 10,000 / 500 rows of `split.shuffle(seed=42)`;
IDs are the original row indices. Every step uses `data.split_sentences`
(newlines → spaces, `nltk.sent_tokenize`, drop sentences under 4 words, keep the first 150).

```bash
# Baselines (k=7 first; re-run with the k chosen by predict.py)
python src/baselines.py --k 7                     # -> outputs/lead_k.jsonl, outputs/tfidf.jsonl

# Greedy ROUGE oracle labels (CPU, ~1 min)       # -> data/oracle/{split}.json, outputs/oracle.jsonl
python src/extractive/oracle.py

# Frozen SciBERT sentence embeddings (CUDA/MPS; ~80 min for train on an M4, resumable)
python src/extractive/embed.py                    # -> data/emb/{split}_{shard}.pt

# BiLSTM ranker, then tune k on validation and write test outputs
python src/extractive/train.py                    # -> checkpoints/bilstm/best.pt
python src/extractive/predict.py                  # -> results/bilstm_k_sweep.csv, outputs/bilstm.jsonl
python src/baselines.py --k <chosen k>
```

Chosen k = 7 (best mean of ROUGE-1/2/Lsum on the 500 validation articles; see
`results/bilstm_k_sweep.csv`). The baselines already use k = 7, so no re-run was needed.
The BiLSTM was trained on the 9,752 training articles with at least one sentence;
the best epoch (4 of 5) was picked by validation loss.

### Evaluation (all systems)

```bash
python src/metrics.py --systems lead_k tfidf oracle bilstm led       # -> results/metrics.csv
python src/factuality.py --systems lead_k tfidf oracle bilstm led    # -> results/summac.csv

python src/annotation.py make --systems led bilstm --n 20            # -> annotation/
python src/annotation.py score                                       # needs annotation/key.json

python src/results_table.py   # -> results/annotation_agreement.csv, annotation.csv (needs key), results_table.md
python src/plots.py           # -> results/figures/*.png (annotation_by_system.png once annotation.csv exists)
```

## Status

- [x] Shared test IDs (`data/test_ids.json`)
- [x] Baselines: Lead-k, TF-IDF, oracle (k=7, same as the tuned BiLSTM k)
- [x] `metrics.py` (all 5 systems in `results/metrics.csv`)
- [x] Extractive: oracle labels, embeddings, BiLSTM (best epoch 4, k=7 tuned on validation)
- [x] Abstractive: LED training, decoding sweep, test outputs
- [x] Factual consistency (SummaC-ZS, 200 test articles: `results/summac.csv`)
- [x] Manual annotation labels (40 items, 2 annotators): 82.5% agreement, Cohen's κ = 0.74
- [ ] Per-system annotation counts (needs `annotation/key.json`) and adjudication of the 7 faithful-vs-minor disagreements
- [x] Combined results table (`results/results_table.md`) and charts (`results/figures/`)
- [ ] Slides

## References

- Cohan et al. (2018). A Discourse-Aware Attention Model for Abstractive Summarization of Long Documents. NAACL-HLT.
- Nallapati, Zhai & Zhou (2017). SummaRuNNer. AAAI.
- Beltagy, Peters & Cohan (2020). Longformer: The Long-Document Transformer.
- Beltagy, Lo & Cohan (2019). SciBERT. EMNLP.
- See, Liu & Manning (2017). Get To The Point: Summarization with Pointer-Generator Networks. ACL.
- Laban et al. (2022). SummaC: Re-Visiting NLI-based Models for Inconsistency Detection in Summarization. TACL.
- Zhang et al. (2020). BERTScore: Evaluating Text Generation with BERT. ICLR.
