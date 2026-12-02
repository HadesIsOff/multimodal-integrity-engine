import math
import re

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.config import AI_LOGISTIC_CENTER, AI_LOGISTIC_SCALE, AI_MIN_TOKENS, AI_MODEL


def load_gpt2():
    """load distilgpt2 for perplexity scoring"""
    tok = AutoTokenizer.from_pretrained(AI_MODEL)
    lm = AutoModelForCausalLM.from_pretrained(AI_MODEL)
    lm.eval()
    return tok, lm


def ai_score(text, det):
    """guess ai probability from sentence perplexity and spread"""
    if len(text.split()) < AI_MIN_TOKENS:
        return None
    tok, lm = det
    sents = [
        s.strip()
        for s in re.split(r"(?<=[.!?])\s+", text)
        if len(s.split()) >= 5
    ][:12]
    if len(sents) < 2:
        return None

    ppls = []
    with torch.no_grad():
        for s in sents:
            enc = tok(s, return_tensors="pt", truncation=True, max_length=256)
            if enc["input_ids"].shape[1] < 2:
                continue
            loss = lm(**enc, labels=enc["input_ids"]).loss
            ppls.append(float(torch.exp(loss).item()))

    if not ppls:
        return None

    sig = float(np.mean(ppls)) + 0.5 * float(np.std(ppls))
    prob = 100.0 / (1.0 + math.exp((sig - AI_LOGISTIC_CENTER) / AI_LOGISTIC_SCALE))
    return round(prob, 1)
