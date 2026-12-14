# jev-open

Author: [Mohammed Abdullah](https://www.linkedin.com/in/mabdullah02/)

A small open decision model: text, a question and up to 16 options in, one calibrated probability per option out, in a single forward pass. LoRA fine-tune of Gemma 3 1B. Model on Hugging Face: https://huggingface.co/abdullah7795/jev-open

This is a baseline, not a competitor to Jev or OpenJev.

Given a text, a question and up to 16 options, the model returns one probability per option in a single forward pass. It reads out the logits of the letters A to P from a causal LM (Gemma 3 1B instruct), with LoRA adapters and a small decision head, trained on public datasets (AG News, Banking77, Emotion, SST-2, IMDB, BoolQ, Yelp, SNLI, MNLI) converted to typed decisions (choice, yes/no, score). Temperatures are fitted per question type.

OpenDecisions is a test set and is never used for training. A small grouped slice is used only to fit the temperatures.

## Setup

```bash
pip install -r requirements.txt
huggingface-cli login            # or: export HF_TOKEN=...
```

Accept the Gemma licence at https://huggingface.co/google/gemma-3-1b-it with the same account.

## Run order (from the repo root)

```bash
python 01_eda.py            # explore OpenDecisions -> outputs/eda/ (plots, eda_summary.md)
python 02_prepare_data.py   # build data/train.jsonl, calib.jsonl, test.jsonl; fetch the base model
python 03_train.py          # train -> outputs/checkpoints/ckpt_epoch*/ and final/
python 04_evaluate.py       # evaluate on the test split -> outputs/results.json
python 05_inference.py      # three demo questions with outputs/checkpoints/final
python 06_use_from_hf.py    # same idea, with the model published on the Hub
```

## Layout

```
config.py        all settings
requirements.txt
decision/        data, prompt, model, metrics
data/            jsonl files written by 02
outputs/         eda/, checkpoints/, results.json
```

## Change the model

Edit `MODEL_ID` in `config.py` (any instruction-tuned causal LM where the letters A to P are single tokens). Other settings (LoRA rank, epochs, batch size) are in the same file.

## Runtime

About 80 minutes of training on a Colab T4 (an estimate).
