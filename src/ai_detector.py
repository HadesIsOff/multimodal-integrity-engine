import math
import re

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.config import AI_LOGISTIC_CENTER, AI_LOGISTIC_SCALE, AI_MIN_TOKENS, AI_MODEL


def load_ai_detector():
    """Load the distilgpt2 tokenizer and model in eval mode."""
    tokenizer = AutoTokenizer.from_pretrained(AI_MODEL)
    model = AutoModelForCausalLM.from_pretrained(AI_MODEL)
    model.eval()
    return tokenizer, model


def estimate_ai_probability(text, detector):
    """Score AI likelihood (0-100) from perplexity and burstiness."""
    words = text.split()
    if len(words) < AI_MIN_TOKENS:
        return None

    tokenizer, model = detector
    sentences = [
        s.strip()
        for s in re.split(r"(?<=[.!?])\s+", text)
        if len(s.split()) >= 5
    ][:12]
    if len(sentences) < 2:
        return None

    perplexities = []
    with torch.no_grad():
        for sent in sentences:
            enc = tokenizer(sent, return_tensors="pt", truncation=True, max_length=256)
            if enc["input_ids"].shape[1] < 2:
                continue
            out = model(**enc, labels=enc["input_ids"])
            perplexities.append(float(torch.exp(out.loss).item()))

    if not perplexities:
        return None

    mean_ppl = float(np.mean(perplexities))
    burstiness = float(np.std(perplexities))
    signal = mean_ppl + 0.5 * burstiness
    prob = 100.0 / (1.0 + math.exp((signal - AI_LOGISTIC_CENTER) / AI_LOGISTIC_SCALE))
    return round(prob, 1)
