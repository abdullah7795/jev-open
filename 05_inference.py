"""Run the trained model on three demo questions."""
import argparse
import os

import config
from decision.model import decide, load_model

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", default=os.path.join(config.CKPT_DIR, "final"))
args = parser.parse_args()

model, tokenizer, cfg = load_model(args.checkpoint)
state = "Order #4411 was charged twice. The second charge is still pending, and the customer asks for the money back."

print(decide(model, tokenizer, cfg, state, "Which team should handle this ticket?",
             {"billing": "Payments, charges and invoices.", "technical": "Bugs, errors and login problems.",
              "refund": "Returns of purchased items."}))
print(decide(model, tokenizer, cfg, state, "Is the customer owed money back?",
             {"true": "The customer was charged more than they should pay.", "false": "Every charge is correct."}, "noul"))
print(decide(model, tokenizer, cfg, state, "How urgent is this ticket?",
             ["Not urgent: can wait a week.", "Normal: handle within two days.", "Urgent: handle today.",
              "Critical: handle now."], "score"))
