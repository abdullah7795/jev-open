"""Decision model: causal LM + LoRA + letter readout with a small decision head."""
import json
import os
import random

import numpy as np
import torch
import torch.nn as nn
from huggingface_hub import snapshot_download
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

import config
from decision.prompt import letter_ids, render

PROJ = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def bf16_ok(device):
    """True if the device is a GPU with native bf16 (compute capability >= 8)."""
    return torch.device(device).type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8


class DecisionModel(nn.Module):
    """z = W0.h (softcapped) + ((h - mu) / sd) A^T + b, read out on the letter tokens."""

    def __init__(self, lm, ids):
        super().__init__()
        self.lm, self.letter_ids = lm, list(ids)
        W0 = lm.get_output_embeddings().weight[ids].detach().clone().float()
        self.register_buffer("W0", W0)
        d = W0.shape[1]
        self.register_buffer("mu", torch.zeros(d))
        self.register_buffer("sd", torch.ones(d))
        self.A = nn.Parameter(torch.zeros(len(ids), d))
        self.b = nn.Parameter(torch.zeros(len(ids)))
        self.softcap = getattr(lm.config, "final_logit_softcapping", None)

    def hidden(self, input_ids, attention_mask, last_idx):
        """Last hidden state at the final real token of each prompt."""
        lm = self.lm.get_base_model() if hasattr(self.lm, "get_base_model") else self.lm
        h = lm.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return h[torch.arange(h.shape[0], device=h.device), last_idx].float()

    def forward(self, input_ids, attention_mask, last_idx, n_opts, **kw):
        h = self.hidden(input_ids, attention_mask, last_idx)
        base = h @ self.W0.T
        if self.softcap:
            base = self.softcap * torch.tanh(base / self.softcap)
        z = base + ((h - self.mu) / self.sd) @ self.A.T + self.b
        slots = torch.arange(z.shape[1], device=z.device)[None]
        return z.masked_fill(slots >= n_opts[:, None], float("-inf"))


def load_base(model_id=config.MODEL_ID, device="cuda"):
    """Load the frozen fp32 base model (no LoRA yet) and its tokenizer."""
    tok = AutoTokenizer.from_pretrained(model_id)
    lm = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float32)
    lm.config.use_cache = False
    return DecisionModel(lm, letter_ids(tok)).to(device), tok


def add_lora(model):
    """Wrap the LM with LoRA adapters on all attention and MLP projections."""
    cfg = LoraConfig(r=config.LORA_R, lora_alpha=config.LORA_ALPHA, lora_dropout=0.0, bias="none", target_modules=PROJ)
    model.lm = get_peft_model(model.lm, cfg)
    model.lm.print_trainable_parameters()
    base = model.lm.get_base_model()
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()


class ItemDataset(torch.utils.data.Dataset):
    def __init__(self, items, shuffle_options):
        self.items, self.shuffle = items, shuffle_options

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return {"item": self.items[i], "shuffle": self.shuffle}


def make_collate(tokenizer):
    """Build a collate function: render prompts, optionally shuffle options, right-pad."""
    pad = tokenizer.pad_token_id or 0

    def collate(batch):
        seqs, n, tgt, hard = [], [], [], []
        for b in batch:
            it, K = b["item"], len(b["item"]["opt_ids"])
            order = list(range(K))
            if b["shuffle"] and it["qtype"] != "score":  # score levels are ordered
                random.shuffle(order)
            seqs.append(render(it, order, tokenizer))
            n.append(K)
            t = torch.zeros(config.MAX_OPTIONS)
            t[:K] = torch.tensor([it["soft"][i] for i in order])
            tgt.append(t)
            hard.append(order.index(it["target"]))
        ids = torch.full((len(seqs), max(map(len, seqs))), pad, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for i, s in enumerate(seqs):
            ids[i, :len(s)] = torch.tensor(s)
            mask[i, :len(s)] = 1
        return dict(input_ids=ids, attention_mask=mask, last_idx=torch.tensor([len(s) - 1 for s in seqs]),
                    n_opts=torch.tensor(n), target=torch.stack(tgt), hard=torch.tensor(hard))

    return collate


def loader(items, tokenizer, bs, shuffle):
    """DataLoader over items; shuffle also shuffles the option order."""
    return torch.utils.data.DataLoader(ItemDataset(items, shuffle), batch_size=bs, shuffle=shuffle,
                                       collate_fn=make_collate(tokenizer))


@torch.no_grad()
def init_std(model, items, tokenizer, device, n=256):
    """Set mu and sd from the frozen last hidden states of the first n items."""
    model.eval()
    hs = []
    for batch in loader(items[:n], tokenizer, 8, False):
        batch = {k: v.to(device) for k, v in batch.items()}
        hs.append(model.hidden(batch["input_ids"], batch["attention_mask"], batch["last_idx"]).cpu())
    h = torch.cat(hs)
    model.mu.copy_(h.mean(0))
    model.sd.copy_(h.std(0).clamp_min(1e-4))


@torch.no_grad()
def predict_logits(model, tokenizer, items, device, bs=8):
    """One array of K logits per item, in the original option order."""
    model.eval()
    out = []
    for batch in loader(items, tokenizer, bs, False):
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16_ok(device)):
            z = model(**batch)
        out += [row[:n].float().cpu().numpy() for row, n in zip(z, batch["n_opts"].tolist())]
    return out


def save_checkpoint(model, out_dir, temperatures=None, extra=None):
    """Write adapter/, decision_head.pt and decision_config.json to out_dir."""
    os.makedirs(out_dir, exist_ok=True)
    model.lm.save_pretrained(f"{out_dir}/adapter")
    torch.save({"A": model.A.detach().cpu(), "b": model.b.detach().cpu(), "mu": model.mu.cpu(),
                "sd": model.sd.cpu(), "letter_ids": model.letter_ids}, f"{out_dir}/decision_head.pt")
    cfg = {"temperatures": temperatures or {}, "system_prompt": config.SYSTEM_PROMPT,
           "max_len": config.MAX_LEN, "base_model": config.MODEL_ID, **(extra or {})}
    json.dump(cfg, open(f"{out_dir}/decision_config.json", "w"), indent=2)


def load_model(path_or_repo, device=None, subfolder=""):
    """Load a saved checkpoint (local dir or Hub repo) in eval mode."""
    path = path_or_repo if os.path.isdir(path_or_repo) else snapshot_download(path_or_repo)
    sub = f"{path}/{subfolder}" if subfolder else path
    cfg = json.load(open(f"{sub}/decision_config.json"))
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    head = torch.load(f"{sub}/decision_head.pt", map_location="cpu")
    base_id = cfg.get("base_model", config.MODEL_ID)  # older checkpoints have no base_model entry
    tok = AutoTokenizer.from_pretrained(base_id)
    lm = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=torch.float32)
    model = DecisionModel(lm, head["letter_ids"])
    model.lm = PeftModel.from_pretrained(lm, f"{sub}/adapter")
    for k in ("A", "b"):
        getattr(model, k).data.copy_(head[k])
    model.mu.copy_(head["mu"])
    model.sd.copy_(head["sd"])
    return model.to(device).eval(), tok, cfg


def decide(model, tokenizer, cfg, state, instructions, criteria, qtype="choice"):
    """One probability per option for a single decision."""
    if qtype == "noul":
        ids, texts = ["true", "false"], [criteria["true"], criteria["false"]]
    elif qtype == "score":
        ids, texts = [str(i) for i in range(len(criteria))], list(criteria)
    else:
        ids, texts = list(criteria.keys()), list(criteria.values())
    assert len(ids) <= config.MAX_OPTIONS, f"at most {config.MAX_OPTIONS} options"
    item = dict(state=state if isinstance(state, str) else json.dumps(state), instructions=instructions,
                opt_ids=ids, opt_texts=texts, qtype=qtype, target=0, soft=[1.0] + [0.0] * (len(ids) - 1))
    z = predict_logits(model, tokenizer, [item], model.A.device)[0].astype(np.float64)
    z = z / cfg["temperatures"].get(qtype, 1.0)
    p = np.exp(z - z.max())
    p /= p.sum()
    if qtype == "noul":
        return {"type": "noul", "noul": float(p[0])}
    return {"type": qtype, qtype: ids[int(p.argmax())], "probabilities": {i: round(float(v), 4) for i, v in zip(ids, p)}}
