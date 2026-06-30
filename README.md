# Prompt-to-PEFT

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Status](https://img.shields.io/badge/status-experimental-orange)

An experimental ML research project investigating whether prompt-engineering analysis can identify which model failures need parameter-efficient fine-tuning (PEFT) rather than better prompts. The core question: if prompting reveals systematic failure modes in a small language model's classification behavior, can targeted fine-tuning fix what prompting cannot?

This is a research project, not a finished system.

**Recent addition includes comparision of finetuned models on ifeval and mmlu datasets and compare results against base models to check for catastrophic forgetting.**

## Current Focus

**Task:** 5-class medical paper classification (PubMed abstracts)  
**Models:** Llama-3.2-1B-Instruct (primary), Qwen2.5-1.5B-Instruct, Gemma-3-1B-it (cross-model validation)  
**Datasets:** ~1909-paper representative set (~380/class) for primary/cross-model evaluation; a ~10k-paper master corpus for dataset-construction sensitivity  
**Classes:** Experimental Studies, Observational Studies, Reviews, Meta-analysis, Case Reports

The project is structured around a two-phase investigation:

1. **Prompt engineering baseline** — Systematic exploration of zero-shot and few-shot prompting to establish performance ceiling and identify failure modes
2. **PEFT intervention** — Fine-tune using QLoRA on the failure modes prompting could not fix, and validate whether parameter updates resolve them

Both phases are complete. Phase 1 ran across three models with statistical validation
(bootstrap CIs, McNemar + FDR, dataset-sensitivity); Phase 2 ran a model-specific QLoRA
probe on Llama that closed the diagnose → tune → verify loop (held-out +0.28 accuracy,
McNemar p≈0). See the "Research framework" and "PEFT targeting" sections below.

## Workflow

### Data Collection

```bash
make collect
```

Fetches balanced samples from PubMed via Entrez API. Papers are filtered by publication type and deduplicated. The collection script is deterministic (seeded + sorted) to ensure reproducibility.

### Experimentation

The original exploratory work lives in `notebooks/experiments/experiment_prompting.ipynb`:

- Zero-shot prompt iterations (V1–V4)
- Few-shot prompting with k=7 examples
- Hierarchical classification variants
- Class ablation experiments
- Bias analysis (recency, position)

Results and interpretation are documented in `notes/experimental/`.

### Research framework (`src/eval/`, `src/report/`)

The experiments are organized as a cache-first, reproducibility-oriented research
pipeline. The objective is **not** to maximize accuracy but to determine whether a
failure is *prompt-sensitive* (fixable by prompting) or *prior-sensitive* (a PEFT
candidate), with statistical backing.

**Cache-first.** All inference writes to a Parquet prediction store
(`data/predictions.parquet`) keyed by a deterministic `prediction_id =
SHA256(sample_id, model_name, prompt_hash, dataset_version)`. Re-running a config is
idempotent, and a fully-cached model is skipped without a GPU load. Every prediction
records model/tokenizer versions, normalized prompt hash, dataset version, generation
parameters, and timestamp. **All statistics run on the cache — inference is never
rerun for analysis.**

Models: `llama` (Llama-3.2-1B-Instruct), `qwen` (Qwen2.5-1.5B-Instruct), `gemma`
(Gemma-3-1B-it). Prompts: `zeroshot_v1..v4`, `fewshot`, `hc` (hierarchical).

```bash
make download-models                 # fetch Qwen (open) + Gemma (gated, needs HF license)
make smoke                           # tiny cache-first end-to-end validation (no real results)

# Inference -> cache (GPU; one-time, then cached):
make primary                         # Phase 2: Llama x 6 prompts on the 1909 set
make cross-model                     # Phase 7: V3 across llama/qwen/gemma
make collect-master && make primary-master && make sensitivity  # Phase 6: ~10k corpus -> cache V3 -> 30-dataset sensitivity

# Analysis (CPU; cached predictions only):
make stats-all                       # Phase 3 bootstrap CIs, 4 McNemar+FDR, 5 failure modes, 8 consistency
make research                        # stats-all + figures (P9) + report (P10) + package (P11)
```

Outputs: `data/*.csv` (per-phase results), `figures/` (P9 plots), `reports/`
(`research_report.md`/`.html`, `executive_summary.md`), `metadata/experiment_manifest.json`,
and a self-contained `research/` bundle. **Statistical methods:** bootstrap CIs (500
iters, full-size resampling with replacement, 2.5/97.5 percentiles); McNemar (exact
binomial when discordant pairs <25 else continuity-corrected χ²) with Benjamini-Hochberg
FDR; dataset-construction sensitivity over 30 stratified resamples (reported as empirical
intervals, not bootstrap CIs).

### PEFT targeting (`src/peft/`) — model-specific, statistically gated

Because the analysis found failures are **model-specific** (no shared cross-model error
destination), PEFT is applied **per-model** against that model's own dominant error sink.
The flow is fully automated and gated on statistical validation:

```bash
make peft         PEFT_MODEL=llama   # target (from cache) -> QLoRA (staging) -> McNemar
                                     #   validate -> PROMOTE to models/finetuned/ if significant
make peft-reeval  PEFT_MODEL=llama   # re-evaluate on held-out master papers; merge to disk if consistent
```

`make peft` selects the target data-drivenly (Llama → Meta-analysis), trains a QLoRA
adapter to a staging dir, and **promotes it to `models/finetuned/` only if** a global
McNemar test shows a significant improvement with no macro-F1 regression. `make peft-reeval`
then confirms on master-corpus papers not seen in training and persists a merged standalone
model if the gain is consistent.

**Result (Llama, held-out 8,169 papers):** accuracy **0.434 → 0.714** (+0.28), macro-F1
0.41 → 0.72, Observational recall 0.21 → 0.87, McNemar p≈0 — the held-out gain reproduces
the in-sample gain (generalization, not memorization). This closes the diagnose → tune →
verify loop for Llama and supports a **model-specific** prior-sensitive failure
(over-prediction of Meta-analysis), not a universal one. See
`notes/experimental/PEFT Llama Meta-analysis adapter.md` and `reports/research_report.md`.

### Notes Structure

The project maintains two types of notes:

- **`notes/experimental/`** — Findings and interpretation: the original single-model notebook logs (`Zero shot prompting.md`, `Few shot prompting.md`) plus the full-run multi-model and PEFT writeups. The machine-generated, FDR-corrected results of record live in `data/` and `reports/research_report.md`.
- **`notes/theoretical/`** — Standalone technical notes on concepts encountered during implementation (regex behavior, streaming, transformer decoding).

The `src/eval` framework executes experiments (writing to the prediction cache); the notes and report interpret them.

## Key Results

The numbers below are from the full cache-first framework run (FDR-corrected). They are
the authoritative results; the original single-model *notebook* exploration (slightly
different numbers due to dedup/decoding) is preserved in `notes/experimental/` and the
full write-up is in `reports/research_report.md`.

### Llama prompt sweep (full 1909 set)

| Version | Accuracy | Notes |
|---------|----------|-------|
| V1 (named, free-text) | 0.266 | Collapses to Reviews |
| V2 (lettered, structured, no defs) | 0.406 | Large jump from task framing alone |
| V3 (concise definitions) | **0.436** | Best zero-shot; all classes active |
| V4 (verbose defs + rules) | 0.314 | Regression — more text degraded signal |
| Few-shot (k=7) | 0.251 | **Below** V3 — one strong example skews the distribution |

**Statistically validated (McNemar + Benjamini-Hochberg):** V3 significantly beats V2
(adj. p=0.004); few-shot significantly underperforms V3 (adj. p≈1e-64). Instruction
framing matters more than definition verbosity. Results are stable across dataset
construction (30-dataset 95% empirical interval [0.423, 0.451]).

### Cross-model — failures are model-specific

| Model | V3 accuracy | Dominant error sink |
|-------|-------------|---------------------|
| Qwen2.5-1.5B | **0.622** | balanced (no collapse) |
| Llama-3.2-1B | 0.436 | Meta-analysis (over-prediction) |
| Gemma-3-1B | 0.168 | Experimental Studies (+ 13% format failures) |

The dominant confusion route is **not shared** across models, so there is no *universal*
prior-sensitive failure — the Meta-analysis over-prediction is Llama-specific. Observational
Studies is not purely a prior problem either: a hierarchical prompt significantly (if
partially) improves its recall, so it has a prompt-sensitive component.

### PEFT outcome (Llama, held-out)

A targeted QLoRA adapter on Llama's dominant error sink (Meta-analysis over-prediction,
which was absorbing Observational and Case Reports) — validated on 8,169 master-corpus
papers **not seen in training**:

| metric | base V3 | + adapter |
|--------|---------|-----------|
| accuracy | 0.434 | **0.714** (+0.28) |
| macro-F1 | 0.410 | **0.716** |
| Observational recall | 0.21 | **0.87** |

McNemar p≈0; the held-out gain reproduces the in-sample gain (generalization, not
memorization). This closes the diagnose → tune → verify loop **for Llama** and supports a
model-specific (not universal) prior-sensitive failure.

## Project Structure

```
prompt_to_peft/
├── src/
│   ├── data/
│   │   ├── collection.py            # PubMed Entrez fetching (primary 1909 set)
│   │   ├── collection_master.py     # ~10k master corpus (sensitivity)
│   │   └── cleaning.py              # Text preprocessing
│   ├── validation/
│   │   └── validate_distribution.py
│   ├── eval/                        # cache-first evaluation harness
│   │   ├── cache.py                 # Parquet prediction store (idempotent)
│   │   ├── models.py prompts.py experiments.py inference.py
│   │   ├── stats.py                 # bootstrap CIs, McNemar + FDR
│   │   ├── analysis.py failure_modes.py phases.py   # phase drivers
│   │   ├── plots.py                 # figures
│   │   └── __main__.py              # pipeline CLI
│   ├── report/                      # research report, manifest, packaging
│   └── peft/                        # model-specific QLoRA: target/train/validate/reeval
├── notebooks/
│   ├── experiments/experiment_prompting.ipynb   # original exploratory work
│   └── scratch/
├── notes/
│   ├── experimental/                # experiment logs + findings (md)
│   └── theoretical/
├── csv_files/dataset/               # datasets (gitignored)
├── models/{downloaded,finetuned}/   # model weights + adapters (gitignored)
└── data/ figures/ reports/ research/ metadata/   # generated artifacts (gitignored)
```

## Limitations

This project is intentionally scoped as experimental research:

- **Not production-ready** — No API, no deployment infrastructure, no error handling beyond basic validation
- **Three small models** — Llama-3.2-1B, Qwen2.5-1.5B, Gemma-3-1B-it; failures are model-specific and may not generalize to other families or scales
- **Domain-specific** — Medical paper classification; "held-out" validation is same-distribution (PubMed), so a genuinely different domain was not tested
- **Prompt ceiling** — Zero-shot V3 (~0.44 on Llama) is the practical prompting limit for this model/task; prompting could not fix the prior-driven failures
- **PEFT scope** — Only Llama received a targeted QLoRA adapter (validated, held-out +0.28); Qwen needs none and Gemma's failure is partly format/instruction-following, so PEFT-for-prior was not applied there

If you're looking for a finished classification system, this is not it. If you're interested in the methodology of using prompt failure modes to guide fine-tuning strategy, the experimental notes document that process.

## Why This Project Exists

The motivation was to test a specific hypothesis: that systematic prompt engineering can surface the exact failure modes that fine-tuning should target, rather than fine-tuning blindly on overall accuracy.

The multi-model analysis refined the original single-model intuition. The failures are stable across dataset construction and largely resistant to prompting (the zero-shot ceiling is ~0.44 on Llama), but they are **model-specific** rather than shared: Llama collapses to Meta-analysis, Gemma to Experimental, while Qwen stays balanced. Observational Studies is not purely a prior problem either — a hierarchical prompt significantly (if partially) improves its recall — so the honest reading is a *model-specific, partly prior-driven* failure, not a universal one.

The hypothesis is **supported for Llama** (not proven, and not universal): a targeted QLoRA adapter on Llama's dominant error sink — Meta-analysis over-prediction, which was absorbing Observational and Case Reports — raised held-out accuracy from 0.434 to 0.714 (McNemar p≈0), with the gain reproducing on papers not seen in training (generalization, not memorization). This closes the diagnose → tune → verify loop for one model. Whether it generalizes to other models and domains remains open; the experimental notes and `reports/research_report.md` document the evidence and its limits.

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -e .
```

Create a `.env` at the repo root for the data-collection and gated-model steps:

```
PUBMED_API_KEY=...   # NCBI key (raises Entrez to 10 req/s) for the master-corpus pull
EMAIL=you@domain     # optional Entrez contact
HF_TOKEN=...         # Hugging Face token (Gemma is gated)
```

Then fetch the models with `make download-models`.

## License

MIT License