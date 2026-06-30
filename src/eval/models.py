"""Model registry and loader.

One model is loaded at a time (the dev box has 8 GB VRAM), so the loader is
written to be called once per model inside the runner, which frees the model
before moving on to the next.
"""
import os
from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.config import DOWNLOADED_DIR


@dataclass(frozen=True)
class ModelSpec:
    key: str                      # short id used on the CLI and in output paths
    path: str                     # local dir (under models/) or HF repo id
    batch_size: int               # inference batch size tuned for 8 GB VRAM
    supports_system_role: bool    # False -> fold system prompt into first user turn
    dtype: torch.dtype = torch.bfloat16
    adapter_path: str | None = None  # optional PEFT adapter dir (set for finetuned specs)


# Base models. batch_size=16 is the measured throughput sweet spot on an 8 GB
# laptop GPU (~4.4 GB peak); larger batches exceed VRAM and thrash via WSL2 GPU
# memory oversubscription, which is dramatically slower.
MODELS: dict[str, ModelSpec] = {
    "llama": ModelSpec(
        key="llama",
        path=os.path.join(DOWNLOADED_DIR, "llama-3.2-1B-instruct"),
        batch_size=16,
        supports_system_role=True,
    ),
    "qwen": ModelSpec(
        key="qwen",
        path=os.path.join(DOWNLOADED_DIR, "qwen2.5-1.5B-instruct"),
        batch_size=16,
        supports_system_role=True,
    ),
    "gemma": ModelSpec(
        key="gemma",
        # gemma-3-1b-it is instruction-tuned and its chat template accepts a
        # system role (folded into the first user turn by the template itself).
        path=os.path.join(DOWNLOADED_DIR, "gemma-3-1B-it"),
        batch_size=16,
        supports_system_role=True,
    ),
}


def get_spec(key: str) -> ModelSpec:
    if key not in MODELS:
        raise KeyError(f"Unknown model '{key}'. Known: {sorted(MODELS)}")
    return MODELS[key]


def register_spec(spec: ModelSpec) -> ModelSpec:
    """Register an ad-hoc spec (e.g. a base+adapter combo) so the runner can use it."""
    MODELS[spec.key] = spec
    return spec


def load_model(spec: ModelSpec):
    """Load (model, tokenizer) for a spec. Left-padding for batched decoding."""
    model = AutoModelForCausalLM.from_pretrained(
        spec.path,
        dtype=spec.dtype,
        device_map="auto",
    )
    if spec.adapter_path:
        # Lazy import: peft is only needed when evaluating a finetuned adapter.
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, spec.adapter_path)

    tokenizer = AutoTokenizer.from_pretrained(spec.path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"

    model.eval()
    return model, tokenizer
