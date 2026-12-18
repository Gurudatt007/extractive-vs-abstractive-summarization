"""Shared helpers for the abstractive (LED) pipeline.

Once Santosh's shared src/data.py exists, load_pubmed and get_test_ids can be
swapped for theirs; just make sure both of you use the same test_ids.json.
"""
import json
import os
import random
import re

import torch
from datasets import load_dataset
from transformers import DataCollatorForSeq2Seq

MODEL_NAME = "allenai/led-base-16384"
DATASET_NAME = "ccdv/pubmed-summarization"
DATASET_CONFIG = "document"  # whole article as one text ("section" splits it by section)

TEST_IDS_PATH = "data/test_ids.json"
TEST_SUBSET_SIZE = 500
TEST_SUBSET_SEED = 42


def load_pubmed(split):
    """Load one split ('train', 'validation', 'test') with fields 'article' and 'abstract'."""
    try:
        return load_dataset(DATASET_NAME, DATASET_CONFIG, split=split)
    except Exception:
        # Older script-based versions of the dataset need this flag.
        return load_dataset(DATASET_NAME, DATASET_CONFIG, split=split, trust_remote_code=True)


def get_test_ids(test_size, path=TEST_IDS_PATH):
    """Indices into the test split that BOTH approaches are evaluated on.

    If the file doesn't exist yet it is created with the agreed seed and size.
    Send the resulting file to your teammate so you both use exactly the same one.
    """
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    ids = sorted(random.Random(TEST_SUBSET_SEED).sample(range(test_size), TEST_SUBSET_SIZE))
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(ids, f)
    print(f"[note] Created {path} (seed={TEST_SUBSET_SEED}, n={TEST_SUBSET_SIZE}). "
          "Share this exact file with your teammate.")
    return ids


def mixed_precision_dtype():
    """bf16 on GPUs that support it (RTX 30xx/40xx do), otherwise fp16."""
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def pick_device():
    """Best available device: an NVIDIA GPU, then Apple Silicon (MPS), then the CPU."""
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def inference_dtype(device):
    """Half precision on CUDA (fast and safe there); full fp32 on MPS and CPU.

    LED in fp16 can overflow on MPS, and the CPU gains nothing from half precision.
    """
    return mixed_precision_dtype() if device == "cuda" else torch.float32


def add_global_attention(input_ids):
    """LED needs global attention on at least the first token (<s>)."""
    gam = torch.zeros_like(input_ids)
    gam[:, 0] = 1
    return gam


class LEDCollator(DataCollatorForSeq2Seq):
    """Pads like DataCollatorForSeq2Seq, then adds LED's global attention mask."""

    def __call__(self, features, return_tensors=None):
        batch = super().__call__(features, return_tensors=return_tensors)
        batch["global_attention_mask"] = add_global_attention(batch["input_ids"])
        return batch


# Final decoding settings, chosen by the sweep on 100 validation articles
# (beam 4 + length penalty 2.0 gave the best ROUGE; see the report).
DEFAULT_DECODING = dict(
    num_beams=4,
    length_penalty=2.0,       # > 1 favours longer outputs; plain beam search prefers short ones
    max_new_tokens=512,
    min_new_tokens=100,
    no_repeat_ngram_size=3,   # never repeat a 3-token sequence
    early_stopping=True,
)


@torch.inference_mode()
def led_summarize(model, tokenizer, texts, device, max_input_len=4096, **decoding):
    """Summarize a batch of articles with a fine-tuned LED model.

    Articles are truncated to max_input_len tokens; LED gets global attention on its
    first token. Keyword arguments override DEFAULT_DECODING (e.g. num_beams=1).
    Returns one summary string per input text.
    """
    settings = {**DEFAULT_DECODING, **decoding}
    enc = tokenizer(texts, max_length=max_input_len, truncation=True,
                    padding=True, return_tensors="pt").to(device)
    out = model.generate(
        input_ids=enc["input_ids"],
        attention_mask=enc["attention_mask"],
        global_attention_mask=add_global_attention(enc["input_ids"]),
        **settings,
    )
    return [s.strip() for s in tokenizer.batch_decode(out, skip_special_tokens=True)]


def make_preprocess_fn(tokenizer, max_input_len, max_target_len):
    """Return a datasets.map function: tokenize articles (inputs) and abstracts (labels)."""
    def preprocess(batch):
        model_inputs = tokenizer(batch["article"], max_length=max_input_len, truncation=True)
        labels = tokenizer(text_target=batch["abstract"], max_length=max_target_len, truncation=True)
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs
    return preprocess


def _split_sentences(text):
    """Rough sentence split (regex) used only by quick_rouge during decoding sweeps."""
    return "\n".join(s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s)


def quick_rouge(preds, refs):
    """Quick ROUGE for tuning decoding settings only.

    Official numbers come from the shared metrics.py so that every system is
    scored identically.
    """
    from rouge_score import rouge_scorer

    keys = ["rouge1", "rouge2", "rougeLsum"]
    scorer = rouge_scorer.RougeScorer(keys, use_stemmer=True)
    totals = {k: 0.0 for k in keys}
    for pred, ref in zip(preds, refs):
        scores = scorer.score(_split_sentences(ref), _split_sentences(pred))
        for k in keys:
            totals[k] += scores[k].fmeasure
    return {k: round(100 * v / max(len(preds), 1), 2) for k, v in totals.items()}
