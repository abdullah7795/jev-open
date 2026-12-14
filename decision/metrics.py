"""Accuracy, calibration, temperature fitting and the Capability score."""
import numpy as np
import pandas as pd

TIER_W = {"easy": .1, "standard": .2, "judge": .3, "hard": .4}
DEFAULT_W = .25   # tiers outside TIER_W (e.g. "public")


def softmax(z, T=1.0):
    """Softmax of logits z at temperature T."""
    z = np.asarray(z, dtype=np.float64) / T
    e = np.exp(z - z.max())
    return e / e.sum()


def ece(conf, correct, bins=15):
    """Expected calibration error with equal-width bins."""
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    if len(conf) == 0:
        return np.nan
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return total


def fit_temperatures(items, logits_list):
    """One temperature per qtype in [1, 15], chosen by mean NLL."""
    grid = np.arange(1.0, 15.0 + 1e-9, 0.05)
    temps = {}
    for t in {it["qtype"] for it in items}:
        pairs = [(z, it["target"]) for it, z in zip(items, logits_list) if it["qtype"] == t]
        nll = [np.mean([-np.log(max(softmax(z, T)[y], 1e-12)) for z, y in pairs]) for T in grid]
        temps[t] = float(grid[int(np.argmin(nll))])
    return temps


def _row(it, z, temps):
    """Per-item metrics for one prediction."""
    p = softmax(z, temps.get(it["qtype"], 1.0))
    K, y = len(p), it["target"]
    onehot = np.eye(K)[y]
    rps = np.sum((np.cumsum(p) - np.cumsum(onehot))[:-1] ** 2) / (K - 1) if K > 1 else 0.0
    return dict(id=it["id"], family=it["family"], tier=it["tier"], qtype=it["qtype"], K=K,
                target=y, correct=bool(p.argmax() == y), conf=float(p.max()),
                p_yes=float(p[0]) if it["qtype"] == "noul" else np.nan,
                nll=float(-np.log(max(p[y], 1e-12))), brier=float(np.sum((p - onehot) ** 2)), rps=rps)


def _intelligence(r):
    """Chance-corrected accuracy per type x tier, tier-weighted, averaged over types."""
    out = []
    for _, sub in r.groupby("qtype"):
        acc = wsum = 0.0
        for tier, s in sub.groupby("tier"):
            ch = float(np.mean(1.0 / s["K"]))
            w = TIER_W.get(tier, DEFAULT_W)
            acc += w * 100 * (s["correct"].mean() - ch) / (1 - ch)
            wsum += w
        out.append(acc / wsum)
    return float(np.mean(out))


def _calibration(r):
    """Mean of 100*(1-ECE/0.5) over hard choice, yes/no and score items."""
    score = lambda c, ok: 100 * (1 - ece(c, ok) / .5)
    parts = []
    ch = r[(r.qtype == "choice") & (r.tier == "hard")]
    if len(ch):
        parts.append(score(ch.conf, ch.correct))
    yn = r[r.qtype == "noul"]
    if len(yn):
        parts.append(score(yn.p_yes, (yn.target == 0).astype(int)))
    sc = r[r.qtype == "score"]
    if len(sc):
        parts.append(.5 * score(sc.conf, sc.correct) + .5 * 100 * (1 - sc.rps.mean()))
    return float(np.mean(parts))


def evaluate(items, logits_list, temps=None):
    """Return (metrics dict, per-item DataFrame)."""
    temps = temps or {}
    r = pd.DataFrame([_row(it, z, temps) for it, z in zip(items, logits_list)])
    m = dict(accuracy=100 * r.correct.mean(), nll=r.nll.mean(), brier=r.brier.mean(),
             ece_top=ece(r.conf, r.correct), intelligence=_intelligence(r), calibration=_calibration(r))
    m["capability"] = (m["intelligence"] + m["calibration"]) / 2
    return {k: float(v) for k, v in m.items()}, r[["id", "family", "tier", "qtype", "correct", "conf"]]


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    items = [dict(id=str(i), family="f", tier=["easy", "hard", "public"][i % 3], qtype="choice",
                  target=int(rng.integers(4))) for i in range(60)]
    sure = [np.eye(4)[it["target"]] * 50 for it in items]
    m, _ = evaluate(items, sure)
    assert m["accuracy"] == 100, m
    flat = [np.zeros(4) for _ in items]
    m, rows = evaluate(items, flat)
    assert abs(m["ece_top"] - abs(.25 - m["accuracy"] / 100)) < 1e-9, m   # conf is 0.25 everywhere
    noisy = [np.eye(4)[it["target"]] * 3 + rng.normal(size=4) * 3 for it in items]
    assert all(1 <= T <= 15 for T in fit_temperatures(items, noisy).values())
    print("metrics ok", m)
