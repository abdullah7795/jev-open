"""Load the published model from the Hub and decide one question (set HF_TOKEN for the gated base model)."""
import config
from decision.model import decide, load_model

model, tokenizer, cfg = load_model(config.HF_REPO)
state = "Order #4411 was charged twice. The second charge is still pending, and the customer asks for the money back."
result = decide(model, tokenizer, cfg, state, "Which team should handle this ticket?",
                {"billing": "Payments, charges and invoices.", "technical": "Bugs, errors and login problems.",
                 "refund": "Returns of purchased items."})
print("answer:", result["choice"])
print("probabilities:", result["probabilities"])
