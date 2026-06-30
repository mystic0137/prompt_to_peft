"""Phase-2 PEFT (QLoRA) targeting.

Consumes the Phase-1 cross-model comparison to pick the class that fails most
consistently (the most common fallback / error sink), builds a targeted SFT
dataset, fine-tunes a LoRA adapter, and re-evaluates with the same harness to
test whether the failure mode resolves.
"""
