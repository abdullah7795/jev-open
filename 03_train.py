"""Train LoRA + decision head on the public items, then fit temperatures on the calibration slice."""
import random

import numpy as np
import torch
from transformers import get_cosine_schedule_with_warmup

import config
from decision.data import load_jsonl
from decision.metrics import fit_temperatures
from decision.model import (add_lora, bf16_ok, init_std, load_base, loader, predict_logits,
                            save_checkpoint)

try:
    from tqdm import tqdm
except ImportError:
    tqdm = lambda x, **kw: x

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def soft_ce(logits, target):
    """Cross-entropy against a soft target distribution; -inf slots are ignored."""
    logp = torch.log_softmax(logits, -1).masked_fill(torch.isinf(logits), 0.0)
    return -(target * logp).sum(-1).mean()


def step_loss(model, batch, use_bf16):
    batch = {k: v.to(DEVICE) for k, v in batch.items()}
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        logits = model(**batch)
    return soft_ce(logits.float(), batch["target"])


@torch.no_grad()
def val_loss(model, dl, use_bf16):
    model.eval()
    return float(np.mean([step_loss(model, b, use_bf16).item() for b in dl]))


def train_epoch(model, dl, optimizer, scheduler, params, use_bf16):
    model.train()
    losses = []
    for i, batch in enumerate(tqdm(dl, desc="train")):
        loss = step_loss(model, batch, use_bf16)
        (loss / config.GRAD_ACCUM).backward()
        losses.append(loss.item())
        if (i + 1) % config.GRAD_ACCUM == 0 or i + 1 == len(dl):
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
    return float(np.mean(losses))


def main():
    random.seed(config.SEED)
    torch.manual_seed(config.SEED)
    train = load_jsonl(f"{config.DATA_DIR}/train.jsonl")
    calib = load_jsonl(f"{config.DATA_DIR}/calib.jsonl")
    model, tok = load_base(device=DEVICE)
    init_std(model, train, tok, DEVICE)  # before LoRA, so mu/sd describe the frozen model
    add_lora(model)

    lora = [p for p in model.lm.parameters() if p.requires_grad]
    head = [model.A, model.b]
    optimizer = torch.optim.AdamW([{"params": lora, "lr": config.LR_LORA, "weight_decay": 0.0},
                                   {"params": head, "lr": config.LR_HEAD, "weight_decay": 0.0}])
    train_dl = loader(train, tok, config.MICRO_BS, True)
    calib_dl = loader(calib, tok, 8, False)
    total = -(-len(train_dl) // config.GRAD_ACCUM) * config.EPOCHS
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(config.WARMUP_RATIO * total), total)
    use_bf16 = bf16_ok(DEVICE)
    print(f"train {len(train)} | calib {len(calib)} | device {DEVICE} | bf16 {use_bf16} | steps {total}")

    for epoch in range(1, config.EPOCHS + 1):
        tr = train_epoch(model, train_dl, optimizer, scheduler, lora + head, use_bf16)
        print(f"epoch {epoch}: train loss {tr:.4f} | val loss {val_loss(model, calib_dl, use_bf16):.4f}")
        save_checkpoint(model, f"{config.CKPT_DIR}/ckpt_epoch{epoch}")

    logits = predict_logits(model, tok, calib, DEVICE)
    temps = fit_temperatures(calib, logits)
    print("temperatures:", temps)
    save_checkpoint(model, f"{config.CKPT_DIR}/final", temperatures=temps)


if __name__ == "__main__":
    main()
