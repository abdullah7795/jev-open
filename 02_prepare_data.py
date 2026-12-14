"""Build data/train.jsonl, calib.jsonl, test.jsonl and pre-download the base model."""
import collections
import os

import pandas as pd
import torch
from huggingface_hub import login
from transformers import AutoModelForCausalLM, AutoTokenizer

import config
from decision.data import (build_public_items, check_overlap, load_opendecisions, save_jsonl,
                           split_opendecisions)


def main():
    if os.environ.get("HF_TOKEN"):
        login(token=os.environ["HF_TOKEN"])
    calib, test = split_opendecisions(load_opendecisions())
    train = build_public_items()
    print("train/test state overlap:", check_overlap(train, test))

    os.makedirs(config.DATA_DIR, exist_ok=True)
    for name, items in [("train", train), ("calib", calib), ("test", test)]:
        save_jsonl(items, os.path.join(config.DATA_DIR, f"{name}.jsonl"))
        print(f"\n{name}: {len(items)} items")
        print(pd.Series(collections.Counter((it["family"], it["qtype"]) for it in items)).to_string())

    AutoTokenizer.from_pretrained(config.MODEL_ID)
    AutoModelForCausalLM.from_pretrained(config.MODEL_ID, torch_dtype=torch.float32)
    print("\nbase model cached:", config.MODEL_ID)


if __name__ == "__main__":
    main()
