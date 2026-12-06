"""Fine-tune LED-base on a PubMed subset.

Usage:
    python src/abstractive/train_led.py --train_size 5000 --max_input_len 2048
    python src/abstractive/train_led.py ... --resume      # continue after an interruption
"""
import argparse
import os

import torch
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)

from common import MODEL_NAME, LEDCollator, load_pubmed, make_preprocess_fn, mixed_precision_dtype


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train_size", type=int, default=5000)
    p.add_argument("--val_size", type=int, default=300, help="for validation loss during training")
    p.add_argument("--max_input_len", type=int, default=2048)
    p.add_argument("--max_target_len", type=int, default=512)
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--grad_accum", type=int, default=16, help="effective batch = batch_size * grad_accum")
    p.add_argument("--optim", default="adamw_torch", help="'adafactor' or 'adamw_bnb_8bit' save memory")
    p.add_argument("--eval_steps", type=int, default=100)
    p.add_argument("--output_dir", default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    out_dir = args.output_dir or f"checkpoints/led-{args.max_input_len}-{args.train_size}"
    dtype = mixed_precision_dtype()

    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
    model.config.use_cache = False  # required with gradient checkpointing

    train = load_pubmed("train").shuffle(seed=args.seed).select(range(args.train_size))
    val = load_pubmed("validation").shuffle(seed=args.seed).select(range(args.val_size))

    preprocess = make_preprocess_fn(tok, args.max_input_len, args.max_target_len)
    cols = train.column_names
    train_tok = train.map(preprocess, batched=True, remove_columns=cols, desc="Tokenizing train")
    val_tok = val.map(preprocess, batched=True, remove_columns=cols, desc="Tokenizing val")

    collator = LEDCollator(tokenizer=tok, model=model, label_pad_token_id=-100)

    targs = Seq2SeqTrainingArguments(
        output_dir=out_dir,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        warmup_ratio=0.05,
        lr_scheduler_type="linear",
        weight_decay=0.01,
        max_grad_norm=1.0,
        optim=args.optim,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=(dtype == torch.bfloat16),
        fp16=(dtype == torch.float16),
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.eval_steps,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        predict_with_generate=False,  # generation during training is too slow; use generate.py
        logging_steps=10,
        report_to="none",
        dataloader_num_workers=0,
        seed=args.seed,
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=targs,
        train_dataset=train_tok,
        eval_dataset=val_tok,
        data_collator=collator,
        processing_class=tok,
    )

    trainer.train(resume_from_checkpoint=True if args.resume else None)

    final_dir = os.path.join(out_dir, "final")
    trainer.save_model(final_dir)
    tok.save_pretrained(final_dir)
    print(f"Saved best model to {final_dir}")


if __name__ == "__main__":
    main()
