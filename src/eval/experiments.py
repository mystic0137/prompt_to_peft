"""Experiment registry: every prompt version and ablation as a config.

An ExperimentSpec is everything run_inference needs to produce a prediction for
one sample. Static experiments use `system_prompt`; ablations that randomize the
prompt per sample use `system_prompt_fn` (called once per sample). `scored_labels`
restricts the label set for class-ablation runs so metrics only cover live classes.
"""
import random
from dataclasses import dataclass, field
from typing import Callable, Optional

from src.config import LABELS
from src.eval import prompts


def _default_user(title: str, abstract: str) -> str:
    return f"Title: {title}\nAbstract: {abstract}"


@dataclass(frozen=True)
class ExperimentSpec:
    name: str
    extractor: Callable[[str], str]
    system_prompt: Optional[str] = None
    system_prompt_fn: Optional[Callable[[], str]] = None
    user_builder: Callable[[str, str], str] = _default_user
    max_new_tokens: int = 10
    scored_labels: list[str] = field(default_factory=lambda: list(LABELS))
    # Canonical text used for prompt_hash / cache identity. Defaults to the
    # system prompt; few-shot/ablation set it explicitly to include the example
    # block so the hash captures the full prompt template. Per-sample randomized
    # prompts (bias_*) use a representative string and are not part of the cached
    # primary phases.
    prompt_text: Optional[str] = None

    def canonical_prompt(self) -> str:
        return self.prompt_text or self.system_prompt or self.name


# ------------------ Concise per-class definitions / examples ------------------ #
# Used to build class-ablation prompts (drop a class definition + its examples).
_CONCISE_DEFS = {
    "A": "A - Experimental Studies:\nInterventional studies where researchers assign treatments (e.g., randomized trials)",
    "B": "B - Observational Studies:\nNo intervention, only observation of outcomes (cohort, case-control)",
    "C": "C - Reviews:\nSummary of existing literature without statistical pooling",
    "D": "D - Meta-analysis:\nSystematic review with quantitative statistical combination of results",
    "E": "E - Case Reports:\nSingle or few patient cases",
}

# Example blocks per class (mirrors the k=7 asymmetric set: 1A/2B/2C/1D/1E).
_EXAMPLES = {
    "A": ["Query:\nTitle: PRP in Diabetic Foot Ulcers\nAbstract: Patients were assigned to treatment groups in an interventional study.\nYour output:\nAnswer: A"],
    "B": [
        "Query:\nTitle: Occupational Noise and Hearing Outcomes\nAbstract: Observational study with no intervention; outcomes measured.\nYour output:\nAnswer: B",
        "Query:\nTitle: Voice Disorder Questionnaire Study\nAbstract: Observational comparison of participants; no treatment applied.\nYour output:\nAnswer: B",
    ],
    "C": [
        "Query:\nTitle: Cochlear Implant Activation Review\nAbstract: Literature review summarizing existing studies; no statistical pooling.\nYour output:\nAnswer: C",
        "Query:\nTitle: Dementia Caregiver Grief Review\nAbstract: Scoping review summarizing literature; no new data or pooling.\nYour output:\nAnswer: C",
    ],
    "D": ["Query:\nTitle: Diabetic Retinopathy in Asia\nAbstract: Meta-analysis combining studies with statistical pooling.\nYour output:\nAnswer: D"],
    "E": ["Query:\nTitle: Tracheoesophageal Fistula Case\nAbstract: Single patient case with clinical findings.\nYour output:\nAnswer: E"],
}

_FEWSHOT_HEADER = """
You are a medical research classifier.

Definitions:

{defs}

---
Task:
Find useful information in title and abstract to help classify paper into one of 5 classes given.
Output only one class which you are highly confident about.
---
Rule:
Follow given output structure and match output structure with examples given

Output format:
Answer: <Class label:(A/B/C/D/E)>
"""

from src.config import LABEL_MAP  # noqa: E402


def _ablation(name: str, keep_letters: list[str]) -> ExperimentSpec:
    """Few-shot prompt restricted to `keep_letters` (class + its examples removed)."""
    defs = "\n\n".join(_CONCISE_DEFS[l] for l in keep_letters)
    system_prompt = _FEWSHOT_HEADER.format(defs=defs)
    examples = "Examples:\n\n" + "\n\n".join(
        ex for l in keep_letters for ex in _EXAMPLES[l]
    ) + "\n"
    scored = [LABEL_MAP[l] for l in keep_letters]
    return ExperimentSpec(
        name=name,
        extractor=prompts.extract_label,
        system_prompt=system_prompt,
        user_builder=lambda t, a, _ex=examples: prompts.fewshot_user_prompt(_ex, t, a),
        max_new_tokens=100,
        scored_labels=scored,
        prompt_text=system_prompt + "\n" + examples,
    )


# ------------------ Bias-experiment builders ------------------ #
def _shuffle_examples_block() -> str:
    """Parse the canonical example block and return it reordered (per-call)."""
    blocks = [b for b in prompts.FEWSHOT_EXAMPLES.strip().split("\n\n") if b.startswith("Query:")]
    random.shuffle(blocks)
    return "Examples:\n\n" + "\n\n".join(blocks) + "\n"


def _shuffled_class_system() -> str:
    shuffled = prompts.CLASS_TUPLES[:]
    random.shuffle(shuffled)
    return prompts.bias_system_prompt(shuffled)


# ------------------ Registry ------------------ #
EXPERIMENTS: dict[str, ExperimentSpec] = {
    "zeroshot_v1": ExperimentSpec(
        name="zeroshot_v1", extractor=prompts.extract_answer_v1,
        system_prompt=prompts.SYSTEM_V1, max_new_tokens=10,
    ),
    "zeroshot_v2": ExperimentSpec(
        name="zeroshot_v2", extractor=prompts.extract_label,
        system_prompt=prompts.SYSTEM_V2, max_new_tokens=10,
    ),
    "zeroshot_v3": ExperimentSpec(
        name="zeroshot_v3", extractor=prompts.extract_label,
        system_prompt=prompts.SYSTEM_V3, max_new_tokens=10,
    ),
    "zeroshot_v4": ExperimentSpec(
        name="zeroshot_v4", extractor=prompts.extract_label,
        system_prompt=prompts.SYSTEM_V4, max_new_tokens=10,
    ),
    "fewshot": ExperimentSpec(
        name="fewshot", extractor=prompts.extract_label,
        system_prompt=prompts.SYSTEM_FEWSHOT,
        user_builder=lambda t, a: prompts.fewshot_user_prompt(prompts.FEWSHOT_EXAMPLES, t, a),
        max_new_tokens=100,
        prompt_text=prompts.SYSTEM_FEWSHOT + "\n" + prompts.FEWSHOT_EXAMPLES,
    ),
    "hc": ExperimentSpec(
        name="hc", extractor=prompts.extract_label,
        system_prompt=prompts.SYSTEM_HC, max_new_tokens=10,
    ),
    "hc_reordered": ExperimentSpec(
        name="hc_reordered", extractor=prompts.extract_label,
        system_prompt=prompts.SYSTEM_HC_REORDERED, max_new_tokens=10,
    ),
    "bias_class_shuffle": ExperimentSpec(
        name="bias_class_shuffle", extractor=prompts.extract_label,
        system_prompt_fn=_shuffled_class_system,
        user_builder=lambda t, a: prompts.fewshot_user_prompt(prompts.FEWSHOT_EXAMPLES, t, a),
        max_new_tokens=100,
    ),
    "bias_example_shuffle": ExperimentSpec(
        name="bias_example_shuffle", extractor=prompts.extract_label,
        system_prompt=prompts.SYSTEM_FEWSHOT,
        user_builder=lambda t, a: prompts.fewshot_user_prompt(_shuffle_examples_block(), t, a),
        max_new_tokens=100,
    ),
    "ablation_remove_d": _ablation("ablation_remove_d", ["A", "B", "C", "E"]),
    "ablation_remove_dc": _ablation("ablation_remove_dc", ["A", "B", "E"]),
    "ablation_remove_dca": _ablation("ablation_remove_dca", ["B", "E"]),
}


def get_experiment(name: str) -> ExperimentSpec:
    if name not in EXPERIMENTS:
        raise KeyError(f"Unknown experiment '{name}'. Known: {sorted(EXPERIMENTS)}")
    return EXPERIMENTS[name]


# Default sweep when --experiments is omitted: the documented Phase-1 set.
DEFAULT_SWEEP = [
    "zeroshot_v1", "zeroshot_v2", "zeroshot_v3", "zeroshot_v4",
    "fewshot", "hc", "hc_reordered",
    "bias_class_shuffle", "bias_example_shuffle",
    "ablation_remove_d", "ablation_remove_dc", "ablation_remove_dca",
]
