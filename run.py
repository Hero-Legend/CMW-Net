"""Training and inference for the conditional multi-window model."""
import argparse
import math
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from data import batch, cail_knowledge, load_split
from model import CMWNet


def validation_score(gold, predictions):
    """Mean of task-wise micro and macro F1, including zero-support labels."""
    gold = gold.astype(bool)
    if gold.shape[1] == 10:
        tasks = [(np.c_[gold, ~gold.any(1)], np.c_[predictions, ~predictions.any(1)])]
    else:
        tasks = [(gold[:, :150], predictions[:, :150]), (gold[:, 150:], predictions[:, 150:])]
    scores = []
    for y, p in tasks:
        hits = (y & p).sum(0)
        total = y.sum(0) + p.sum(0)
        scores.extend([2 * hits.sum() / max(total.sum(), 1),
                       (2 * hits / np.maximum(total, 1)).mean()])
    return float(np.mean(scores))


@torch.inference_mode()
def predict(model, data, size, device):
    model.eval()
    logits = []
    n = len(data[2])
    for start in range(0, n, size):
        inputs, _ = batch(data, np.arange(start, min(start + size, n)), device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            output = model(*inputs)
        logits.append(output.float().cpu().numpy())
    return np.concatenate(logits)


def train(model, training, validation, args, device):
    cail = args.dataset == "cail"
    epochs, warmup, floor = (15, 6114, 1e-6) if cail else (8, 451, 0.0)
    n = len(training[2])
    last = epochs * math.ceil(n / 16) - 1
    groups = [list(model.encoder.parameters()),
              [p for name, p in model.named_parameters() if not name.startswith("encoder.")]]
    rates = (2e-5, 1e-4)
    opt = torch.optim.AdamW([dict(params=p, lr=r) for p, r in zip(groups, rates)],
                            weight_decay=0.01)
    step, best, stale = 0, -1.0, 0
    torch.manual_seed(args.seed)
    for epoch in range(1, epochs + 1):
        model.train()
        order = np.random.default_rng(args.seed + 1000 + epoch).permutation(n)
        for start in range(0, n, 16):
            indices = order[start:start + 16]
            for group, lr in zip(opt.param_groups, rates):
                if step < warmup:
                    group["lr"] = lr * (step + 1) / warmup
                else:
                    phase = math.pi * (step - warmup) / (last - warmup)
                    group["lr"] = floor + (lr - floor) * (1 + math.cos(phase)) / 2
            opt.zero_grad(set_to_none=True)
            for offset in range(0, len(indices), args.batch):
                rows = indices[offset:offset + args.batch]
                inputs, target = batch(training, rows, device)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    output = model(*inputs)
                loss = model.loss(output.float(), target)
                (loss * (len(rows) / len(indices))).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            step += 1

        predictions = predict(model, validation, args.batch, device) > 0
        score = validation_score(validation[3], predictions)
        print(f"Epoch {epoch}   validation Q {score * 100:.4f}", flush=True)
        if score > best:
            best, stale = score, 0
            torch.save(model.state_dict(), args.checkpoint)
        else:
            stale += 1
            if cail and stale >= 4:
                break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["train", "predict"])
    parser.add_argument("dataset", choices=["cail", "ecthr"])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--knowledge", type=Path, help="CAIL knowledge directory")
    parser.add_argument("--encoder", required=True, help="Local BERT directory")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="New .npy file for native logits")
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--batch", type=int, choices=[1, 2, 4, 8])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.dataset == "cail" and args.knowledge is None:
        parser.error("CAIL requires --knowledge")
    if args.action == "train":
        if args.split != "validation" or args.output:
            parser.error("Training uses train and validation only")
        if args.checkpoint.exists():
            parser.error("Choose a new checkpoint path")
        args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    elif not args.checkpoint.is_file() or not args.output or args.output.exists():
        parser.error("Prediction requires an existing checkpoint and a new output path")

    args.batch = args.batch or (8 if args.dataset == "cail" else 4)
    torch.set_num_threads(2)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda" and not torch.cuda.is_bf16_supported():
        parser.error("Use a BF16-capable GPU or CPU")
    tokenizer = AutoTokenizer.from_pretrained(args.encoder, use_fast=True, local_files_only=True)
    knowledge = cail_knowledge(args.knowledge, tokenizer) if args.dataset == "cail" else None
    torch.manual_seed(args.seed)
    model = CMWNet(args.encoder, multi_window=True, knowledge=knowledge)
    if args.action == "train":
        train(model.to(device), load_split(args.dataset, args.data, "train", tokenizer),
              load_split(args.dataset, args.data, "validation", tokenizer), args, device)
    else:
        model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
        inputs = load_split(args.dataset, args.data, args.split, tokenizer)
        logits = predict(model.to(device), inputs, args.batch, device)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("xb") as stream:
            np.save(stream, logits)


if __name__ == "__main__":
    main()
