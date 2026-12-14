"""All settings in one place. Edit here, not in the scripts."""
import os

# ---- model ----
MODEL_ID = "google/gemma-3-1b-it"      # any instruction-tuned causal LM with single-token letters A-P
HF_REPO = "abdullah7795/jev-open"      # where the trained model lives on the Hub
MAX_OPTIONS = 16                        # letters A..P
MAX_LEN = 1024                          # max prompt tokens; long evidence is shortened
LETTERS = [chr(ord("A") + i) for i in range(MAX_OPTIONS)]
SYSTEM_PROMPT = ("Apply the supplied criterion to the supplied evidence. Choose exactly one listed option. "
                 "Respond with only its uppercase letter, with no explanation or reasoning.")

# ---- data ----
DATASET_ID = "jgeuter/OpenDecisions"    # test set only, never used for training
N_PER_DATASET = 500                     # public training items per source dataset
MAX_TEXT_CHARS = 1200                   # long public texts are cut to this many characters
VAL_FRAC_OD = 0.15                      # share of OpenDecisions used only to fit temperatures
SEED = 42

# ---- training ----
LORA_R, LORA_ALPHA = 32, 64
EPOCHS = 2
MICRO_BS, GRAD_ACCUM = 4, 4             # effective batch = 16
LR_LORA, LR_HEAD = 3e-4, 1e-4
WARMUP_RATIO = 0.1

# ---- paths (relative to the code/ folder) ----
ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
OUT_DIR = os.path.join(ROOT, "outputs")
CKPT_DIR = os.path.join(OUT_DIR, "checkpoints")   # ckpt_epoch1/, ckpt_epoch2/, final/
