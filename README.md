# Extractive vs. Abstractive Summarization of Biomedical Research Articles

**Team 112** · Gurudatt Pramod Gaonkar · Santosh Vasisht Sunkara · NLP course project, Fall 2026

We compare two neural approaches to summarizing PubMed research articles:

- **Extractive:** frozen SciBERT sentence embeddings + a BiLSTM sentence ranker trained on
  greedy ROUGE oracle labels; the summary is the top 7 sentences in article order.
- **Abstractive:** LED (Longformer Encoder-Decoder, `allenai/led-base-16384`) fine-tuned on
  8,000 articles with 4,096-token inputs.

Both are evaluated on the same 500 test articles with ROUGE, BERTScore, length/style statistics,
SummaC-style factual consistency and a blinded manual faithfulness annotation (κ = 0.74).
The full write-up is `report/Team112_Final_Report.pdf`.

| System | R-1 | R-2 | R-Lsum | BERTScore | SummaC | Major errors (human) |
|---|---|---|---|---|---|---|
| Lead-7 | 37.61 | 13.07 | 34.09 | 2.36 | 0.94 | – |
| TF-IDF | 39.88 | 15.33 | 35.66 | 5.33 | 0.91 | – |
| **BiLSTM (extractive)** | **48.14** | **22.10** | **43.97** | **17.14** | 0.91 | **0%** |
| LED (abstractive) | 42.66 | 16.70 | 37.55 | 14.31 | 0.72 | 70% |
| Oracle (upper bound) | 62.23 | 35.91 | 57.37 | 31.43 | 0.91 | – |

---

## 1. Quick start (about 10 minutes)

```bash
# 1. Create and activate a virtual environment (Python 3.10-3.12)
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Mac / Linux

# 2. Install PyTorch for your machine, then the rest (see the top of requirements.txt)
pip install torch --index-url https://download.pytorch.org/whl/cu126   # NVIDIA GPU
pip install torch                                                     # Mac or CPU only
pip install -r requirements.txt

# 3. Run the unit tests (offline, a few seconds)
pytest -q

# 4. Run the demo on one article with both systems
python demo.py --text_file examples/article_5434.txt --reference_file examples/reference_5434.txt
```

`demo.py` prints the Lead-7, BiLSTM and LED summaries and scores each one (ROUGE against the
reference, length, novel bigrams and SummaC factuality). Results are saved to
`outputs/demo/demo_<name>.json`. On first use it downloads SciBERT (~440 MB), our fine-tuned
LED (~650 MB, from the Hugging Face Hub) and the NLI model for SummaC (~370 MB).

Other ways to run it:

```bash
python demo.py                       # test article 5434, loaded from the PubMed dataset
python demo.py --id 2910             # any test-split index, 0..6657
python demo.py --text_file my.txt    # any article as plain text (no reference -> no ROUGE)
python demo.py --skip_led            # skip LED (generation takes a few minutes on a CPU)
python demo.py --skip_factuality     # skip SummaC
python demo.py --device cpu          # force a device (cuda, mps or cpu)
```

Expected run time for one article: about 10-20 s on an NVIDIA GPU; on a CPU, LED generation
takes a few minutes (use `--skip_led` for a fast check).

---

## 2. What is in this submission

```
├── demo.py                     # standalone demo: both systems + evaluation on one article
├── README.md                   # this user manual
├── requirements.txt
├── report/                     # final report (PDF) and its LaTeX source and figures
├── examples/                   # article 5434 and its reference abstract, for the demo
├── checkpoints/bilstm/best.pt  # trained BiLSTM ranker (4.8 MB); LED is on the Hugging Face Hub
├── data/test_ids.json          # the 500 shared test article indices
├── src/
│   ├── data.py                 # dataset loading, sentence splitting, shared splits      (Santosh)
│   ├── baselines.py            # Lead-k and TF-IDF baselines                              (Santosh)
│   ├── metrics.py              # ROUGE, BERTScore, length, repetition, novel bigrams      (Santosh)
│   ├── extractive/
│   │   ├── oracle.py           # greedy ROUGE oracle labels + oracle upper bound          (Santosh)
│   │   ├── embed.py            # frozen SciBERT sentence embeddings (cached)              (Santosh)
│   │   ├── model.py            # BiLSTM ranker, data loading and batching                 (Santosh)
│   │   ├── train.py            # training with weighted BCE, best epoch by val loss       (Santosh)
│   │   └── predict.py          # tune k on validation, write test summaries               (Santosh)
│   ├── abstractive/
│   │   ├── common.py           # shared LED helpers, decoding settings, test IDs          (Gurudatt)
│   │   ├── check_gpu.py        # GPU memory / speed test before training                  (Gurudatt)
│   │   ├── train_led.py        # LED fine-tuning                                          (Gurudatt)
│   │   ├── generate.py         # LED generation (decoding sweep and test outputs)         (Gurudatt)
│   │   └── upload_to_hub.py    # publish the trained LED to the Hugging Face Hub          (Gurudatt)
│   ├── factuality.py           # SummaC-ZS factual consistency for all systems            (Gurudatt)
│   ├── annotation.py           # blinded manual annotation: make items, score, kappa      (Gurudatt)
│   ├── inspect_flagged.py      # list SummaC-flagged summaries for error analysis         (Gurudatt)
│   ├── show_context.py         # show where keywords occur in an article                  (Gurudatt)
│   ├── pick_example.py         # choose a short example article for slides / report      (Gurudatt)
│   ├── dataset_stats.py        # dataset statistics tables                                (Gurudatt)
│   ├── plots.py                # figures in results/figures/                              (Santosh)
│   └── results_table.py        # combined results table                                   (Santosh)
├── tests/                      # unit tests (pytest), offline
├── outputs/                    # summaries of every system for the 500 test articles (JSONL)
│   └── sweep/                  # LED decoding-sweep outputs on validation articles
├── results/                    # metrics.csv, summac.csv, k sweep, dataset stats, figures
└── annotation/                 # 40 blinded items, guidelines, both annotators' labels, key
```

### Shared conventions

- Dataset: `ccdv/pubmed-summarization`, config `"document"` (fields `article`, `abstract`).
- Article ID = integer row index in the Hugging Face split.
- Test set: 500 articles, `sorted(random.Random(42).sample(range(6658), 500))`, stored in
  `data/test_ids.json` (checksum: the IDs sum to 1,613,254).
- Training subsets: the first 10,000 (extractive) or 8,000 (LED) rows of `train.shuffle(seed=42)`.
  All tuning uses the validation split; the test set only produced the final outputs.
- Output format: `outputs/<system>.jsonl`, one line per article: `{"id": 1234, "summary": "..."}`.
- Seed 42 everywhere.

---

## 3. Reproducing all results

Every step reads and writes files relative to the project root. Times are for our hardware
(NVIDIA RTX 4050 Laptop GPU, 6 GB, for LED and SummaC; Apple M4 for SciBERT and the BiLSTM).

### 3.1 Extractive pipeline

```bash
python src/baselines.py --k 7               # Lead-7 and TF-IDF -> outputs/lead_k.jsonl, tfidf.jsonl
python src/extractive/oracle.py             # oracle labels (~1 min, CPU) -> data/oracle/, outputs/oracle.jsonl
python src/extractive/embed.py              # SciBERT embeddings (~95 min on Apple M4) -> data/emb/
python src/extractive/train.py              # BiLSTM, 5 epochs -> checkpoints/bilstm/best.pt
python src/extractive/predict.py            # tune k on validation, write outputs/bilstm.jsonl
```

### 3.2 Abstractive pipeline (needs an NVIDIA GPU with at least 6 GB)

```bash
python src/abstractive/check_gpu.py                                   # memory and speed check
python src/abstractive/train_led.py --train_size 8000 --max_input_len 4096   # ~3 h -> checkpoints/led-4096-8000/
# Decoding sweep on 100 validation articles (quick ROUGE printed with --score)
python src/abstractive/generate.py --model_dir checkpoints/led-4096-8000/final --split validation --n 100 --num_beams 1 --score --out outputs/sweep/val_greedy.jsonl
python src/abstractive/generate.py --model_dir checkpoints/led-4096-8000/final --split validation --n 100 --num_beams 4 --length_penalty 1.0 --score --out outputs/sweep/val_b4_lp1.jsonl
python src/abstractive/generate.py --model_dir checkpoints/led-4096-8000/final --split validation --n 100 --num_beams 4 --length_penalty 2.0 --score --out outputs/sweep/val_b4_lp2.jsonl
python src/abstractive/generate.py --model_dir checkpoints/led-4096-8000/final --split validation --n 100 --num_beams 4 --length_penalty 2.0 --max_input_len 2048 --score --out outputs/sweep/val_b4_lp2_in2048.jsonl
# Final test outputs (~45 min)
python src/abstractive/generate.py --model_dir checkpoints/led-4096-8000/final --split test --out outputs/led.jsonl
```

`--model_dir` also accepts our Hub model, so you can skip training:
`--model_dir Gurudatt007/led-base-pubmed-summarization`.

### 3.3 Evaluation

```bash
python src/metrics.py --systems lead_k tfidf oracle bilstm led       # -> results/metrics.csv
python src/factuality.py --systems lead_k tfidf oracle bilstm led    # -> results/summac.csv (~35 min)
python src/annotation.py score                                       # -> label shares and kappa
python src/inspect_flagged.py --system led                           # SummaC-flagged LED summaries
python src/dataset_stats.py                                          # -> results/dataset_stats.csv
python src/plots.py                                                  # -> results/figures/
```

`python src/annotation.py make --systems led bilstm --n 20` recreates the blinded items
(it overwrites the label files, so don't run it on the submitted annotation).

---

## 4. Troubleshooting

| Problem | Fix |
|---|---|
| `Torch not compiled with CUDA enabled` | pip installed the CPU build. `pip uninstall torch`, then reinstall with the CUDA index URL above (check `nvidia-smi` for your CUDA version). |
| Dataset loading error about remote code | Use `datasets<4.0` (as in requirements.txt); our loaders retry with `trust_remote_code=True`. |
| Hugging Face symlink warning on Windows | Harmless; it only uses a little more disk space. |
| LED generation very slow | You are on CPU. Use `python demo.py --skip_led`, or a GPU. |
| `BiLSTM checkpoint not found` | `checkpoints/bilstm/best.pt` must be present (it is included in the submission zip). |
| Out of GPU memory | Close other GPU apps; for training, lower `--max_input_len` to 2048. |

---

## 5. Before submitting (checklist)

1. `pytest -q` passes.
2. The LED model is on the Hugging Face Hub (`python src/abstractive/upload_to_hub.py --repo_id <user>/led-base-pubmed-summarization`)
   and `LED_HUB_ID` in `demo.py` matches it.
3. `checkpoints/bilstm/best.pt` is present.
4. `python demo.py --id 5434` runs, then copy `outputs/demo/article_5434.txt` and
   `outputs/demo/reference_5434.txt` into `examples/`.
5. `python demo.py --text_file examples/article_5434.txt --reference_file examples/reference_5434.txt` runs.
6. `python make_submission.py` writes `Team112.FinalProject.zip`.
