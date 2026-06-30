"""Generic batched inference — one function replacing the notebook's 3 copies.

Determinism: greedy decoding (do_sample=False, no temperature arg which would
otherwise warn), DataLoader shuffle=False, and a fixed RNG seed so the per-sample
prompt randomization in the bias experiments is reproducible across runs.
"""
import random

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.eval.experiments import ExperimentSpec
from src.eval.models import ModelSpec

SEED = 42


def _build_messages(system_prompt: str, user_content: str, spec: ModelSpec):
    """Chat messages, folding system into the user turn for models without a
    system role (Gemma-3's template raises on a system message)."""
    if spec.supports_system_role:
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]
    return [{"role": "user", "content": f"{system_prompt}\n\n{user_content}"}]


def run_inference(model, tokenizer, dataset, exp: ExperimentSpec, model_spec: ModelSpec):
    """Run `exp` over `dataset`, returning a list of {SampleId, prediction, raw}."""
    random.seed(SEED)
    torch.manual_seed(SEED)

    loader = DataLoader(dataset, batch_size=model_spec.batch_size, shuffle=False)
    results = []

    for batch in tqdm(loader, desc=f"{model_spec.key}:{exp.name}", leave=False):
        ids = batch["SampleId"].tolist()

        message_batch = []
        for title, abstract in zip(batch["ArticleTitle"], batch["Abstract"]):
            system_prompt = exp.system_prompt_fn() if exp.system_prompt_fn else exp.system_prompt
            user_content = exp.user_builder(title, abstract)
            message_batch.append(_build_messages(system_prompt, user_content, model_spec))

        inputs = tokenizer.apply_chat_template(
            message_batch,
            padding=True,
            truncation=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(model.device)

        input_length = inputs["input_ids"].shape[1]

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=exp.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )

        generated = outputs[:, input_length:]
        decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)

        for sample_id, text in zip(ids, decoded):
            results.append({
                "SampleId": sample_id,
                "prediction": exp.extractor(text),
                "raw": text,
            })

    return results
