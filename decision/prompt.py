"""Prompt rendering: letter readout token ids and chat-template prompts."""
import json

import config


def letter_ids(tokenizer):
    """One token id per answer letter."""
    ids = []
    for letter in config.LETTERS:
        enc = tokenizer.encode(letter, add_special_tokens=False)
        assert len(enc) == 1, f"letter {letter} is not one token: {enc}"
        ids.append(enc[0])
    return ids


def user_message(item, order, state):
    opts = [{"letter": config.LETTERS[j], "description": f"{item['opt_ids'][i]}: {item['opt_texts'][i]}"}
            for j, i in enumerate(order)]
    return json.dumps({"evidence": state, "criterion": item["instructions"], "options": opts},
                      ensure_ascii=False)


def render(item, order, tokenizer):
    """Chat-template token ids; the evidence is shortened if the prompt exceeds MAX_LEN."""
    state = item["state"]
    for _ in range(8):
        msgs = [{"role": "system", "content": config.SYSTEM_PROMPT},
                {"role": "user", "content": user_message(item, order, state)}]
        ids = tokenizer.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True)
        if not isinstance(ids, list):
            ids = ids["input_ids"]
        if len(ids) <= config.MAX_LEN:
            return ids
        keep = max(50, int(len(state) * (config.MAX_LEN / len(ids)) * 0.95))
        state = state[:keep // 2] + " [...] " + state[-keep // 2:]
    return ids[-config.MAX_LEN:]
