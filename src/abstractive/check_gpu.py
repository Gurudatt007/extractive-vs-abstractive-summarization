"""Measure whether LED-base fits on your GPU and how long training/generation will take.

Usage:
    python src/abstractive/check_gpu.py
    python src/abstractive/check_gpu.py --lengths 2048 3072 4096
"""
import argparse
import time

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from common import MODEL_NAME, add_global_attention, mixed_precision_dtype


def gb(x):
    return x / 1024 ** 3


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lengths", type=int, nargs="+", default=[2048, 4096])
    p.add_argument("--target_len", type=int, default=512)
    p.add_argument("--steps", type=int, default=5)
    p.add_argument("--train_size", type=int, default=10000, help="for the time estimate")
    p.add_argument("--gen_tokens", type=int, default=300, help="typical abstract length in tokens")
    p.add_argument("--beams", type=int, default=4)
    args = p.parse_args()

    assert torch.cuda.is_available(), "CUDA not available: install the CUDA build of PyTorch."
    props = torch.cuda.get_device_properties(0)
    dtype = mixed_precision_dtype()
    print(f"GPU: {props.name} | memory: {gb(props.total_memory):.1f} GB | precision: {dtype}")

    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME).cuda()
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(dtype == torch.float16))
    vocab = tok.vocab_size

    print("\n--- Training step (batch size 1, gradient checkpointing) ---")
    for L in args.lengths:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        input_ids = torch.randint(5, vocab, (1, L), device="cuda")
        labels = torch.randint(5, vocab, (1, args.target_len), device="cuda")
        batch = dict(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            global_attention_mask=add_global_attention(input_ids),
            labels=labels,
        )
        try:
            times = []
            for step in range(args.steps):
                torch.cuda.synchronize()
                t0 = time.time()
                with torch.autocast("cuda", dtype=dtype):
                    loss = model(**batch).loss
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                if step > 0:  # skip warm-up step
                    times.append(time.time() - t0)
            sec = sum(times) / len(times)
            hours = sec * args.train_size / 3600
            print(f"input {L:>5}: peak {gb(torch.cuda.max_memory_allocated()):.2f} GB | "
                  f"{sec:.2f} s/example | ~{hours:.1f} h per epoch on {args.train_size} articles")
        except torch.cuda.OutOfMemoryError:
            print(f"input {L:>5}: OUT OF MEMORY")
            opt.zero_grad(set_to_none=True)

    del opt
    torch.cuda.empty_cache()

    print(f"\n--- Generation (beam {args.beams}, {args.gen_tokens} new tokens) ---")
    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    model.eval()
    model.to(dtype)
    for L in args.lengths:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        input_ids = torch.randint(5, vocab, (1, L), device="cuda")
        try:
            torch.cuda.synchronize()
            t0 = time.time()
            with torch.inference_mode():
                model.generate(
                    input_ids=input_ids,
                    attention_mask=torch.ones_like(input_ids),
                    global_attention_mask=add_global_attention(input_ids),
                    num_beams=args.beams,
                    min_new_tokens=args.gen_tokens,
                    max_new_tokens=args.gen_tokens,
                )
            torch.cuda.synchronize()
            sec = time.time() - t0
            print(f"input {L:>5}: peak {gb(torch.cuda.max_memory_allocated()):.2f} GB | "
                  f"{sec:.1f} s/article | ~{sec * 1000 / 3600:.1f} h for 1,000 test articles")
        except torch.cuda.OutOfMemoryError:
            print(f"input {L:>5}: OUT OF MEMORY")

    print("\nSend these numbers back and we'll pick the training subset size and input length.")


if __name__ == "__main__":
    main()
