# Phase 2 — Targeted PEFT Outcome (Llama, Meta-analysis sink)

> **STATUS: FULL RESULT.** Diagnose → tune → verify loop closed for Llama with
> statistical backing and a held-out (out-of-training-sample) confirmation.
> Artifacts: `models/finetuned/llama-lora-fallback/` (adapter + `validation.json`),
> `models/finetuned/llama-merged-fallback/` (standalone merged model),
> `models/finetuned/llama-fallback-heldout_reeval.json`. Reproduce: `make peft` then
> `make peft-reeval` (PEFT_MODEL=llama).

## Decision logic (why PEFT, why model-specific)

The cross-model analysis showed the failures are dataset-stable, prompt-resistant, and
**model-specific** (no shared cross-model error destination → no *universal* PEFT
candidate). The defensible move was therefore a **per-model** probe: fine-tune Llama
against *its own* dominant error sink. Target was selected data-drivenly from the cache:
Llama V3's dominant error destination is **Meta-analysis** (620 misrouted errors), with
**Experimental Studies** as the most-absorbed contrast class.

## Method

QLoRA (4-bit nf4 base, LoRA r=16/α=32 on attention projections), 1 epoch, TRL SFTTrainer.
Targeted SFT set built from the primary 1909 corpus, oversampling the target + contrast
classes (assistant label = true class, teaching the boundary the prior collapses).
Adapter trained to a staging dir; promotion gated on a global McNemar test.

## Results

**In-sample (primary 1909; ~90% overlaps training — upper bound):**
accuracy 0.436 → 0.729, macro-F1 0.410 → 0.727; McNemar b=56 c=616, p≈3.9e-103 → PROMOTED.

**Held-out (8,169 master-corpus papers NOT in training — the trustworthy number):**

| metric | base V3 | merged adapter |
|---|---|---|
| accuracy | 0.434 | **0.714** (+0.28) |
| macro-F1 | 0.410 | **0.716** |
| Observational recall | 0.21 | **0.87** |
| Case Reports recall | 0.28 | **0.67** |
| Reviews recall | 0.50 | **0.71** |
| Experimental recall | 0.26 | **0.42** |
| Meta-analysis recall | 0.94 | 0.92 |

McNemar b=294, c=2581, p≈0 → consistent=True. The held-out gain (+0.28) reproduces the
in-sample gain (+0.29) → **generalization, not memorization**. Gains concentrate on the
classes Meta-analysis was absorbing (Observational, Case Reports), while Meta-analysis
recall is essentially unchanged — i.e. the adapter corrected the *over-prediction*
without degrading the target class.

## Interpretation (hedged, per claim rules)

Evidence supports that Llama's Meta-analysis over-prediction was a **model-specific
prior-sensitive failure**: invariant to prompting (ceiling ~0.44 across V1–V4 / few-shot /
hierarchical) and to dataset construction (30-dataset 95% interval [0.423, 0.451]), yet
corrected by a targeted QLoRA adapter whose improvement was statistically significant and
**generalized to held-out papers**. This closes the project's core diagnose→tune→verify
loop for Llama and supports the central thesis — that systematic prompt-failure analysis
can localize a parameter-update target — **for this model**.

## Limits

- Single model (Llama-3.2-1B) and single domain (PubMed abstracts).
- "Held-out" is **same-distribution** (PubMed, same query/date window); a genuinely
  different domain/taxonomy was not tested.
- Supports a **model-specific** prior-sensitivity claim, not a universal one. Gemma's
  failure is partly format/instruction-following (13% unparseable) — a different problem;
  PEFT-for-prior was not applied there. Qwen needs no intervention (already balanced).
