# Multi-Model Findings — Full Run

> **STATUS: FULL-RUN RESULTS (supersedes the earlier n=25 preliminary signals).**
> Source: complete cache-first pipeline over the 1909-paper representative set
> (`dataset_version=pubmed_cleaned_diverse_v1`) + a 10,000-paper master corpus
> (`pubmed_master_10k_v1`, all classes ≥370 unique). Models: Llama-3.2-1B-Instruct,
> Qwen2.5-1.5B-Instruct, Gemma-3-1B-it. Greedy decoding; bootstrap=500 (full-size,
> with replacement); McNemar with Benjamini-Hochberg FDR; 30-dataset sensitivity.
> All statistics computed from `data/predictions.parquet`. Full report:
> `reports/research_report.md`. Language follows the project's claim-construction
> rules (hedged; significance gated on FDR-adjusted p<0.05).

## Headline

The cross-model evidence **does not support** a universal, prior-sensitive failure
mode. At full scale with FDR control, dominant error destinations are
**model-specific, not shared** (`dominant_destination_shared = False` for every
class, `data/failure_mode_consistency.csv`). This **tempers the earlier single-model
hypothesis**: the Meta-analysis over-prediction prior is a property of *Llama*, not a
task-intrinsic failure shared across model families.

## Prompt sweep (Llama, full 1909)

| prompt | accuracy | macro-F1 | Observational recall | Meta-analysis recall |
|---|---|---|---|---|
| zeroshot_v1 | 0.266 | 0.187 | 0.139 | 0.000 |
| zeroshot_v2 | 0.406 | 0.351 | 0.245 | 0.883 |
| **zeroshot_v3** | **0.436** | **0.410** | 0.229 | 0.930 |
| zeroshot_v4 | 0.314 | 0.262 | 0.026 | 0.369 |
| fewshot | 0.251 | 0.175 | 0.008 | 1.000 |
| hc | 0.376 | 0.335 | **0.325** | 0.374 |

Reproduces the documented single-model pattern: V3 best, V4 regresses, few-shot
collapses, Meta-analysis heavily over-predicted under V3. (V3=0.436 here vs 0.458 in
the older `Zero shot prompting.md`; small gap from pipeline differences — dedup,
ordering, `skip_special_tokens` decoding — does not change any conclusion.)

## Research questions (FDR-corrected)

1. **V3 > V2?** Evidence suggests **yes, significant** — BH-adjusted McNemar p=0.0044
   (43.6% vs 40.6%).
2. **Few-shot underperforms?** Evidence suggests **yes, strongly** — BH p≈1.4e-64
   (25.1% vs 43.6%), consistent with a single strong in-context example skewing the
   distribution.
3. **Is Observational prompt-insensitive?** Evidence suggests **no** — the hierarchical
   prompt significantly raises Observational recall over V3 (0.23 → 0.32, BH p=2.1e-4).
   Observational has a **prompt-sensitive component**, so it does *not* meet the
   prompt-insensitive criterion.
4. **Stable across dataset construction?** Evidence suggests **yes** — across 30
   resampled datasets accuracy mean 43.6%, 95% empirical interval [42.3%, 45.1%]
   (std 0.008); Observational recall [0.194, 0.245]. (Empirical intervals, not
   bootstrap CIs.)
5. **Stable across model families?** Evidence suggests **no** — V3 Observational recall:
   Llama 0.229, Qwen 0.575, Gemma 0.000. Overall V3 accuracy: Qwen 0.622 > Llama 0.436
   > Gemma 0.168.
6. **Strongest PEFT candidates?** **None supported** — no failure mode is both
   prompt-insensitive and shares a cross-model error destination.

## Model-specific failure routes (V3)

- **Llama** — broad collapse onto **Meta-analysis** (the documented prior); Meta recall 0.93.
- **Qwen** — strongest model (62%); routes Experimental→Observational and Observational→Experimental.
- **Gemma** — collapses onto **Experimental Studies**; Observational / Reviews / Case Reports recall = 0.00.

Because the dominant destinations differ by model, the observed behavior appears
**model-specific rather than task-intrinsic** — indicating architecture- or
pretraining-specific characteristics rather than a shared, prior-sensitive boundary.

## Implications for the PEFT hypothesis

The framework was designed to avoid over-claiming, and it did its job here: the cheap
single-model "Observational/Meta-analysis is a prior problem" story **did not survive
cross-model validation with FDR control**. A defensible next step is *not* a blanket
PEFT claim but a **model-specific** investigation — e.g. whether a Llama-targeted
adapter reduces its Meta-analysis over-prediction — evaluated pre/post with this same
cached harness. PEFT remains out of scope for now (per direction).

## Note on model choice

Cross-model conclusions concern **Gemma-3-1B-it** (downloaded/validated), not the
spec's stated "Gemma-2-2B-Instruct". Gemma's near-total collapse on three classes is a
1B-class observation and should not be generalized to larger Gemma variants.

---
*Earlier n=25 smoke signals (now superseded): they had suggested Llama & Qwen both
fell back to Meta-analysis and hinted at a shared route. The full run shows that was an
artifact of the tiny sample — Qwen's true dominant routes differ from Llama's.*
