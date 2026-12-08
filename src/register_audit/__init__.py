"""Measurement code for "Advice Before Understanding: Where Counsellor-Side
Language Models Depart from Professional Practice" (AAAI 2027).

Modules
-------
data       conversation records, hashed splits, matched-next-turn measurement points
generate   next-turn generation (local Hugging Face + LoRA, or an OpenAI-compatible endpoint)
segment    span segmentation with SaT
oncoco     OnCoCo span labels from the released classifier
annotate   HSS and VRM span labels from a zero-shot LLM labeller
crosswalk  mapping of the three schemes onto Advice / Information / Understanding
validity   degenerate-generation rule
index      premature-solutioning index, bootstrap interval, professional band
judge      pairwise LLM judge and win rates
sft_data   training pools for the adapters
train      LoRA fine-tuning
vram       memory-aware batch sizing for training
"""

__version__ = "1.0.0"
