"""Evaluate a checkpoint (or the zero-shot base model) on the OpenDecisions test split."""
import argparse
import json
import os

import pandas as pd
import torch

import config
from decision import data, metrics, model as dm


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--checkpoint", help="local checkpoint dir or Hugging Face repo id")
    g.add_argument("--zero-shot", action="store_true", help="evaluate the base model without adapters")
    return p.parse_args()


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.zero_shot:
        model, tok = dm.load_base(device=device)
    else:
        model, tok, _ = dm.load_model(args.checkpoint, device=device)
    calib = data.load_jsonl(os.path.join(config.DATA_DIR, "calib.jsonl"))
    test = data.load_jsonl(os.path.join(config.DATA_DIR, "test.jsonl"))

    z_calib = dm.predict_logits(model, tok, calib, device)
    z_test = dm.predict_logits(model, tok, test, device)
    temps = metrics.fit_temperatures(calib, z_calib)
    raw, _ = metrics.evaluate(test, z_test)
    cal, rows = metrics.evaluate(test, z_test, temps)

    print("temperatures:", {k: round(v, 2) for k, v in temps.items()})
    print(pd.DataFrame({"raw": raw, "+ temperature": cal}).round(3).to_string())
    print("\nAccuracy (%) by qtype x tier")
    print((rows.groupby(["qtype", "tier"]).correct.mean() * 100).round(1).to_string())
    print("\nAccuracy (%) by family")
    print((rows.groupby("family").correct.mean() * 100).sort_values().round(1).to_string())

    os.makedirs(config.OUT_DIR, exist_ok=True)
    out = dict(model="zero-shot" if args.zero_shot else args.checkpoint, temperatures=temps,
               test_raw=raw, test_calibrated=cal)
    with open(os.path.join(config.OUT_DIR, "results.json"), "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
