"""Data: OpenDecisions parsing, public training items, splitting and jsonl io."""
import json
import random
import re

import numpy as np

import config

YES = {"yes", "true", "1", "y"}
PANEL_MIX = 0.5   # soft target = (1-mix)*one-hot + mix*panel mean, when no exact target_probs


def parse_json_maybe(x):
    """Nested fields can arrive as dicts, JSON strings or numpy arrays: convert to plain Python."""
    if isinstance(x, str):
        if x.strip()[:1] in ("{", "["):
            try:
                return json.loads(x)
            except ValueError:
                return x
        return x
    if isinstance(x, np.ndarray):
        return [parse_json_maybe(v) for v in x.tolist()]
    if isinstance(x, dict):
        return {k: parse_json_maybe(v) for k, v in x.items() if v is not None}
    if isinstance(x, (list, tuple)):
        return [parse_json_maybe(v) for v in x]
    return x


def as_list(x):
    """Probability field -> list of floats, dict, or None."""
    if x is None or isinstance(x, dict):
        return x
    if isinstance(x, (int, float)):
        return None if x != x else [float(x)]
    return [float(v) for v in x]


def parse_row(r):
    """One raw row -> (qtype, opt_ids, opt_texts, target)."""
    q, crit = r["question"], r["question"].get("criteria")
    labels = [str(x) for x in (r["labels"] if isinstance(r["labels"], list) else [])]
    exp = str(r["expected"]).strip()
    if q.get("type") in ("noul", "yes_no", "yesno", "binary", "bool"):
        d = crit if isinstance(crit, dict) else {}
        texts = [d.get("true", d.get("yes", "")), d.get("false", d.get("no", ""))]
        return "noul", ["true", "false"], [str(t) for t in texts], 0 if exp.lower() in YES else 1
    if q.get("type") == "score":
        if isinstance(crit, dict):
            num = lambda k: float(k) if re.fullmatch(r"-?\d+(\.\d+)?", str(k)) else 1e9
            texts = [crit[k] for k in sorted(crit, key=num)]
        else:
            texts = list(crit)
        target = labels.index(exp) if exp in labels else int(float(exp))
        return "score", [str(i) for i in range(len(texts))], [str(t) for t in texts], target
    ids = labels or list(crit)
    texts = [crit.get(k, "") if isinstance(crit, dict) else "" for k in ids]
    return "choice", ids, [str(t) for t in texts], ids.index(exp)


def panel_mean(r):
    return r["panel"].get("mean") if isinstance(r["panel"], dict) else None


def noul_flip(parsed, field):
    """True if a yes/no probability vector agrees better with `expected` as [false, true]."""
    agree = [0, 0]
    for r, (qt, _, _, tgt) in parsed:
        v = as_list(r["target_probs"] if field == "target_probs" else panel_mean(r))
        if qt != "noul" or v is None or isinstance(v, dict) or len(v) != 2:
            continue
        for flip in (0, 1):
            agree[flip] += int(int(np.argmax(v[::-1] if flip else v)) == tgt)
    return agree[1] > agree[0]


def align(v, qt, k, flip):
    """Probability field -> normalised list of k floats in option order, or None."""
    v = as_list(v)
    if v is None:
        return None
    if isinstance(v, dict):
        p = v.get("true", v.get("yes")) if qt == "noul" else None
        return None if p is None else [float(p), 1 - float(p)]
    if qt == "noul" and len(v) == 1:
        return [v[0], 1 - v[0]]
    if len(v) != k:
        return None
    if qt == "noul" and flip:
        v = v[::-1]
    s = sum(v)
    return [x / s for x in v] if s > 0 else None


def to_item(r, parsed, flips):
    qt, ids, texts, target = parsed
    onehot = [float(i == target) for i in range(len(ids))]
    tp = align(r["target_probs"], qt, len(ids), flips["target_probs"])
    pm = align(panel_mean(r), qt, len(ids), flips["panel_mean"])
    if tp is not None:
        soft = tp
    elif pm is not None:
        soft = [(1 - PANEL_MIX) * a + PANEL_MIX * b for a, b in zip(onehot, pm)]
    else:
        soft = onehot
    g = r.get("group")
    return dict(id=r["id"], family=r["family"], tier=r["tier"], language=r.get("language"), qtype=qt,
                state=r["state_str"], instructions=r["question"].get("instructions", ""),
                opt_ids=ids, opt_texts=texts, target=target, soft=soft, exact_probs=tp is not None,
                group_key=str(g) if g is not None and str(g) not in ("nan", "None") else str(r["id"]))


def rows_to_items(df):
    """Parsed OpenDecisions dataframe -> item dicts (yes/no order checked against expected)."""
    parsed = [(r, parse_row(r)) for _, r in df.iterrows()]
    flips = {f: noul_flip(parsed, f) for f in ("panel_mean", "target_probs")}
    items = [to_item(r, p, flips) for r, p in parsed]
    return [it for it in items if len(it["opt_ids"]) <= config.MAX_OPTIONS]


def load_opendecisions():
    """Download and parse OpenDecisions into items."""
    from datasets import load_dataset
    ds = load_dataset(config.DATASET_ID)
    df = ds[list(ds.keys())[0]].to_pandas()
    for col in ("question", "labels", "panel", "provenance", "target_probs"):
        if col in df.columns:
            df[col] = df[col].apply(parse_json_maybe)
    df["state_str"] = df["state"].apply(
        lambda s: s if isinstance(s, str) else json.dumps(parse_json_maybe(s), ensure_ascii=False))
    return rows_to_items(df)


def mk(name, k, state, instr, labels, texts, target, qtype="choice"):
    onehot = [float(i == target) for i in range(len(labels))]
    return dict(id=f"{name}-{k}", family=f"public_{name}", tier="public", language="en", qtype=qtype,
                state=state[:config.MAX_TEXT_CHARS], instructions=instr, opt_ids=labels, opt_texts=texts,
                target=target, soft=onehot, exact_probs=False, group_key=f"{name}-{k}")


def choice_item(rng, name, k, state, instr, names, gold, max_opts=8):
    """Multiple-choice item; large label sets are subsampled to max_opts options (gold kept)."""
    opts = list(names)
    if len(names) > max_opts:
        others = [n for n in names if n != names[gold]]
        rng.shuffle(others)
        opts = [names[gold]] + others[:max_opts - 1]
        rng.shuffle(opts)
    return mk(name, k, state, instr, opts, [o.replace("_", " ") for o in opts], opts.index(names[gold]))


def yn_item(name, k, state, instr, yes, true_desc, false_desc):
    return mk(name, k, state, instr, ["true", "false"], [true_desc, false_desc], 0 if yes else 1, "noul")


def build_public_items(n_per_dataset=config.N_PER_DATASET, seed=config.SEED):
    """Mini training bank from nine public datasets, one-hot targets, shuffled."""
    from datasets import load_dataset
    rng = random.Random(seed)

    def sample(ds):
        idx = list(range(len(ds)))
        rng.shuffle(idx)
        return enumerate(ds[i] for i in idx[:n_per_dataset])

    pub = []
    for name, hf, text, instr in [("agnews", "fancyzhx/ag_news", "text", "Which topic does this news article belong to?"),
                                  ("banking77", "PolyAI/banking77", "text", "What is the customer's banking intent?")]:
        d = load_dataset(hf, split="train")
        pub += [choice_item(rng, name, k, r[text], instr, d.features["label"].names, r["label"]) for k, r in sample(d)]
    d = load_dataset("dair-ai/emotion", "split", split="train")
    pub += [choice_item(rng, "emotion", k, r["text"], "Which emotion does the author express?",
                        d.features["label"].names, r["label"]) for k, r in sample(d)]
    d = load_dataset("stanfordnlp/sst2", split="train")
    pub += [yn_item("sst2", k, r["sentence"], "Is the sentiment of this text positive?", r["label"] == 1,
                    "The sentiment is positive.", "The sentiment is negative.") for k, r in sample(d)]
    d = load_dataset("stanfordnlp/imdb", split="train")
    pub += [yn_item("imdb", k, r["text"], "Is this movie review positive?", r["label"] == 1,
                    "The review is positive.", "The review is negative.") for k, r in sample(d)]
    d = load_dataset("google/boolq", split="train")
    pub += [yn_item("boolq", k, r["passage"],
                    f"Based on the passage, is the answer to this question yes? Question: {r['question']}?",
                    bool(r["answer"]), "Yes.", "No.") for k, r in sample(d)]
    d = load_dataset("Yelp/yelp_review_full", split="train")
    stars = ["1 star (terrible)", "2 stars (poor)", "3 stars (average)", "4 stars (good)", "5 stars (excellent)"]
    pub += [mk("yelp", k, r["text"], "How many stars does the reviewer give?", [str(i) for i in range(5)],
               stars, r["label"], "score") for k, r in sample(d)]
    texts = ["The hypothesis must be true given the premise.", "The hypothesis may or may not be true.",
             "The hypothesis must be false given the premise."]
    for name, hf in [("snli", "stanfordnlp/snli"), ("mnli", "nyu-mll/multi_nli")]:
        d = load_dataset(hf, split="train").filter(lambda r: r["label"] in (0, 1, 2))
        pub += [mk(name, k, f"Premise: {r['premise']}\nHypothesis: {r['hypothesis']}",
                   "What is the relation between the premise and the hypothesis?",
                   ["entailment", "neutral", "contradiction"], texts, r["label"]) for k, r in sample(d)]
    rng.shuffle(pub)
    return pub


def split_opendecisions(items, val_frac=config.VAL_FRAC_OD, seed=config.SEED):
    """Grouped split: (calib_items for temperature fitting, test_items)."""
    from sklearn.model_selection import GroupShuffleSplit
    gss = GroupShuffleSplit(n_splits=1, test_size=val_frac, random_state=seed)
    test_i, calib_i = next(gss.split(np.zeros(len(items)), groups=[it["group_key"] for it in items]))
    return [items[i] for i in calib_i], [items[i] for i in test_i]


def check_overlap(train_items, test_items):
    """Number of train states identical (lowercased, stripped) to a test state."""
    test_states = {it["state"].lower().strip() for it in test_items}
    return sum(it["state"].lower().strip() in test_states for it in train_items)


def save_jsonl(items, path):
    with open(path, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
