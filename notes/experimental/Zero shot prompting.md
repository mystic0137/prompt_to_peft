# Zero-Shot Prompting  Experimentation Notes

> **Provenance:** original single-model (Llama) exploration from
> `notebooks/experiments/experiment_prompting.ipynb`. These numbers (e.g. V3 = 45.84%)
> are a faithful record of that notebook run and are intentionally left unchanged. The
> later cache-first framework reproduced V3 at ≈0.436 on the deduped set (minor
> dedup/decoding differences) and extended the study to three models with statistical
> validation — see `notes/experimental/Multi-model preliminary observations.md` and
> `reports/research_report.md` for the authoritative, FDR-corrected results.

**Task:** 5-class classification of PubMed papers (title + abstract)  
**Dataset:** 1909 samples (91 duplicates and cross-labeled samples removed from original 2000), ~380 per class  
**Model:** Meta-Llama-3.2-1B-Instruct 
**Controls:** temperature=0, do_sample=False across all versions  
**Baseline:** Random chance = 20% | Upper bound = TBD (fine-tuned BERT)

---

## Prompt Structure Note

All versions use a consistent three-section structure: class definitions or labels, a Task section, and a Rules/Output format section. V2 and V3 were also tested without the Task/Rules sections — those unstructured results appear only in the Structural Analysis section and are not part of the main experiment log.

---

## Experiment Log

### V1 — Free-text Output, Named Categories
**Accuracy: 24.20%**

No definitions. Output constrained to category name via XML tags. The numbered list format and XML output wrapper provided implicit task framing, which is why this version did not suffer the structural collapse seen in unstructured V2.

```
Output only category name
DONT include category number
Output format: "<answer>output here</answer>"
```

| Prediction | Count |
|---|---|
| Reviews | 1686 |
| Experimental Studies | 69 |
| Unknown | 67 |
| Observational Studies | 52 |
| Case Reports | 35 |

```
                       precision  recall  f1-score  support
 Experimental Studies       0.38    0.07      0.11      390
Observational Studies       0.48    0.06      0.11      388
              Reviews       0.23    0.96      0.37      397
        Meta-analysis       0.00    0.00      0.00      358
         Case Reports       0.80    0.07      0.14      376
```

88.3% of predictions land on Reviews. Recall for that class hits 0.96 while precision is 0.23 — the model is not classifying, it is defaulting. Meta-analysis receives zero predictions across the full 1909-sample run (F1 = 0.00). The 67 Unknown outputs are format non-compliance — the model generated strings outside the constrained vocabulary — and are counted as wrong in all eval metrics.

Without semantic grounding, the model falls back on its pretraining frequency distribution over PubMed publication types. "Reviews" is the highest-frequency type by name in that distribution, so it absorbs the majority of uncertain predictions. The XML output format was enough to keep responses parseable, but not enough to push the model toward actual content-based decisions.

---

### V2 — Letter-Constrained Output, No Definitions
**Accuracy: 41.02%**

Output constrained to a single letter (A–E). No definitions. Task/Rules/Output format section present.

```
You MUST choose exactly ONE option:
A - Experimental Studies
B - Observational Studies
C - Reviews
D - Meta-analysis
E - Case Reports

Task:
Find useful information in title and abstract to help classify paper into one of 5 classes given.
Output only one class which you are highly confident about.

Output format:
Answer: <Class label:(A/B/C/D/E)>
```

| Prediction | Count |
|---|---|
| Reviews | 1336 |
| Meta-analysis | 421 |
| Observational Studies | 106 |
| Experimental Studies | 25 |
| Case Reports | 20 |
| Unknown | 1 |

```
                       precision  recall  f1-score  support
 Experimental Studies       0.56    0.04      0.07      390
Observational Studies       0.92    0.25      0.40      388
              Reviews       0.25    0.84      0.38      397
        Meta-analysis       0.77    0.90      0.83      358
         Case Reports       0.80    0.04      0.08      376
```

Despite carrying no definitions, this version reaches 41.02% — a 16.82 point jump over V1. Meta-analysis achieves recall = 0.90 and F1 = 0.83, the strongest single-class result in any zero-shot run. What changed is not semantic content but task framing: the explicit Task and Output format sections tell the model what it is supposed to do with the class list. Reviews still dominates at 1336 predictions, and Experimental Studies and Case Reports remain largely suppressed, but the prediction distribution is noticeably more spread than V1.

One important caveat: when V2 was tested without the Task/Rules section (same labels, no framing), accuracy dropped to 13.90% with Case Reports dominating at 60%. That 27-point gap from adding framing alone is the largest single effect measured in this entire experiment set. The structural analysis section below quantifies this in detail.

---

### V3 — Letter-Constrained Output + Concise Definitions
**Accuracy: 45.84%** ← best zero-shot result

```
A - Experimental Studies:
Interventional studies where researchers assign treatments (e.g., randomized trials)

B - Observational Studies:
No intervention, only observation of outcomes (cohort, case-control)

C - Reviews:
Summary of existing literature without statistical pooling

D - Meta-analysis:
Systematic review with quantitative statistical combination of results

E - Case Reports:
Single or few patient cases
```

| Prediction | Count |
|---|---|
| Meta-analysis | 916 |
| Reviews | 499 |
| Experimental Studies | 214 |
| Observational Studies | 151 |
| Case Reports | 129 |

```
                       precision  recall  f1-score  support
 Experimental Studies       0.46    0.25      0.33      390
Observational Studies       0.73    0.28      0.41      388
              Reviews       0.43    0.54      0.48      397
        Meta-analysis       0.37    0.94      0.53      358
         Case Reports       0.87    0.30      0.44      376
```

V3 is the first version where all five classes show non-zero recall simultaneously. The concise definitions are doing genuine discriminative work — the phrase "quantitative statistical combination of results" is strong enough to activate Meta-analysis predictions across a wide range of inputs, while the negative framing of Observational Studies ("no intervention") combined with the cohort/case-control examples is sufficient to surface that class at recall = 0.28, its best result across any prompt version.

Experimental Studies recall (0.25) stays weak. The definition mentions "randomized trials" as the primary example, but the dataset's Experimental class also contains Comparative Studies and Multicenter Studies that do not match that description closely. The definition is effectively narrower than the actual class, generating false negatives for a substantial portion of the true positives. Meta-analysis over-predicts (916 vs a true prevalence of ~358) because "quantitative statistical combination" matches many abstracts that discuss data aggregation in passing without performing formal pooling.

---

### V4 — Letter-Constrained Output + Verbose Definitions + Explicit Decision Rules
**Accuracy: 30.49%** ← regression from V3

```
A - Experimental Studies:
Researchers actively assign an intervention (drug, procedure, or treatment) to participants.
Includes RCTs, non-randomized clinical trials, comparative treatment studies, and multicenter trials.
...
Note: A systematic review WITHOUT statistical pooling → C (Reviews)
      A systematic review WITH statistical pooling → D (Meta-analysis)
```

| Prediction | Count |
|---|---|
| Reviews | 1616 |
| Meta-analysis | 135 |
| Case Reports | 106 |
| Observational Studies | 46 |
| Experimental Studies | 6 |

```
                       precision  recall  f1-score  support
 Experimental Studies       1.00    0.02      0.03      390
Observational Studies       0.33    0.04      0.07      388
              Reviews       0.23    0.92      0.36      397
        Meta-analysis       0.74    0.28      0.41      358
         Case Reports       0.89    0.25      0.39      376
```

Adding explicit decision rules and expanded per-class descriptions produced a 15.35 point regression. Reviews dominance returns at 84.7%, Meta-analysis recall collapses from 0.94 to 0.28, and Experimental Studies essentially disappears (6 predictions despite precision = 1.00 on those 6). The model encountered conflicting signals across the overlapping definitions and resolved the ambiguity by defaulting to the broadest safe category.

The "systematic review WITH/WITHOUT pooling" decision rule was intended to sharpen the Reviews/Meta-analysis boundary, but it introduced the word "systematic review" into the Reviews definition, which the model's pretraining associates strongly with Meta-analysis under PubMed conventions. More text did not produce more clarity — it produced more surface area for conflicting signals.

---

## Structural Analysis — Instruction Clarity Effect

V2 and V3 were each tested with and without the Task/Rules/Output format section to isolate structure from semantic content.

| Version | Without Task Section | With Task Section | Delta |
|---|---|---|---|
| V2 (no definitions) | 13.90% | 41.02% | **+27.12%** |
| V3 (with definitions) | 35.20% | 45.84% | **+10.64%** |

V2 without task framing collapsed to Case Reports at 60% — the model had no instruction about what to do, so it fell back on a token-level prior over the letter options. Adding the Task section shifted the collapse class entirely (Case Reports → Reviews) and raised accuracy by 27 points without changing a single word of semantic content.

V1 was unaffected by this analysis (23.65% → 24.20%) because it happened to be structurally complete from the start. The numbered list and XML output format were functioning as implicit task framing all along.

The gap between the structure effect (+27.12 for V2) and the definition effect (+4.82 for V3 vs V2) is roughly 5.6×. Prompt structure is not cosmetic.

There is a further sub-semantic effect worth noting. Changing the header from "Definitions:" to "You MUST choose exactly ONE option:" with identical class content shifted accuracy by ~1.2 points and changed the prediction distribution. Including "match output structure with example given" in the Rules section — even in a zero-shot prompt with no examples — also produced a measurable output shift. Neither change adds any information; both alter token-level priors. Prompt sensitivity extends below the level of semantics.

This evidence establishes the failure mode hierarchy:

```
Instruction clarity >> Semantic prior (mode collapse) >> Class hierarchy
```

---

## Summary Table

| Version | Definitions | Task Section | Accuracy | Dominant Class | Dead Class |
|---|---|---|---|---|---|
| V1 | None (names) | Implicit | 24.20% | Reviews (88.3%) | Meta-analysis |
| V2 (no task) | None | ✗ | 13.90% | Case Reports (60%) | Observational Studies |
| V2 | None | ✓ | 41.02% | Reviews (70%) | — |
| V3 (no task) | Concise | ✗ | 35.20% | — | Experimental Studies |
| V3 | Concise | ✓ | **45.84%** | Meta-analysis (48%) | — |
| V4 | Verbose + rules | ✓ | 30.49% | Reviews (84.7%) | Experimental Studies |

---

## Key Findings

The largest accuracy gain in the entire experiment set — 27 points — came from adding task framing to V2 with no semantic change whatsoever. By comparison, adding definitions on top of that structure (V3 vs V2) contributed only 4.82 points. The implication is that a model receiving a list of class names but no instruction about how to use them will behave more like a language completion task than a classification task.

Definitions are necessary but they operate within the ceiling set by task framing. V3's concise one-line-per-class definitions were sufficient to activate non-zero recall across all five classes simultaneously, which no other version achieved. Expanding those definitions to two lines with explicit boundary rules (V4) destroyed that signal — the model appeared to resolve definition overlap by retreating to the broadest available category.

Prediction distributions across all versions remain heavily skewed relative to true class prevalence. At V3's best of 45.84%, Meta-analysis receives 48% of predictions against a true prevalence of ~18.8%. The semantic prior is partially suppressed by task framing and definitions but never eliminated under zero-shot conditions. Observational Studies, the only negatively-defined class in this taxonomy, consistently achieves the lowest recall across all versions — its best result is 0.28 in V3.

---

## Notes on Dataset Schema

```python
STUDY_TYPE_MAP = {
    "Experimental Studies": ["Randomized Controlled Trial", "Clinical Trial Protocol",
                             "Comparative Study", "Multicenter Study"],
    "Observational Studies": ["Observational Study", "Evaluation Study"],
    "Reviews": ["Review", "Systematic Review", "Scoping Review"],
    "Meta-analysis": ["Meta-Analysis"],
    "Case Reports": ["Case Reports"]
}
```

The Reviews/Meta-analysis boundary in this schema is determined by whether statistical pooling occurred, not by study design type. A Systematic Review without pooling falls under Reviews; the same design with pooling becomes Meta-analysis. This is non-standard relative to PubMed MeSH conventions, where Systematic Review is a distinct type associated with Meta-analysis. The mismatch between the schema convention and the model's pretraining prior is a persistent structural source of Reviews↔Meta-analysis confusion across all versions.

---

## Hierarchical Classification

Rather than asking the model to match an abstract against five classes simultaneously, these two variants force a binary gating decision first — does the study assign an intervention? — before resolving the final class. The motivation was to break the model's tendency to jump directly to the strongest semantic prior (Meta-analysis) by inserting an orthogonal decision upstream.

### HC Original
**Accuracy: 38.71%**

Decision sequence under NO: statistical pooling → C → E → B.

```
Task:
First, determine:
Does the study assign an intervention? (YES or NO)

Then decide final class:

If YES → A

If NO:
- statistical pooling → D
- literature summary → C
- single/few patients → E
- otherwise → B
```

| Prediction | Count |
|---|---|
| Experimental Studies | 985 |
| Observational Studies | 508 |
| Meta-analysis | 253 |
| Case Reports | 143 |
| Unknown | 13 |
| Reviews | 7 |

```
                       precision  recall  f1-score  support
 Experimental Studies       0.34    0.86      0.49      390
Observational Studies       0.26    0.34      0.29      388
              Reviews       0.00    0.00      0.00      397
        Meta-analysis       0.62    0.44      0.51      358
         Case Reports       0.80    0.30      0.44      376
```

The YES/NO gate on intervention works as intended — Meta-analysis predictions collapse from 916 (V3) to 253, because the model must first commit that no intervention was assigned before it can reach D. Experimental Studies recall jumps to 0.86 at the cost of low precision (0.34), meaning the YES branch is firing too broadly and pulling in Observational and Review papers that involve some form of applied methodology. Reviews becomes a dead class (7 predictions, F1 = 0.00) because "statistical pooling" sits first in the NO branch and absorbs papers that would otherwise fall under C.

### HC Reordered
**Accuracy: 40.86%**

Decision sequence under NO reordered: E → C → D → B.

```
If NO:
- single/few patients → E
- literature summary → C
- statistical pooling → D
- otherwise → B
```

| Prediction | Count |
|---|---|
| Experimental Studies | 809 |
| Observational Studies | 631 |
| Case Reports | 236 |
| Meta-analysis | 217 |
| Reviews | 9 |
| Unknown | 7 |

```
                       precision  recall  f1-score  support
 Experimental Studies       0.38    0.78      0.51      390
Observational Studies       0.28    0.46      0.35      388
              Reviews       0.22    0.01      0.01      397
        Meta-analysis       0.68    0.41      0.51      358
         Case Reports       0.62    0.39      0.48      376
```

Moving D lower in the NO branch and placing E and C ahead of it produced a meaningful shift. Observational Studies recall reaches 0.46 — its best result across every experiment in this entire benchmark, including zero-shot and few-shot. Meta-analysis precision improves to 0.68 even though total predictions drop further to 217. The decision rule order inside the hierarchical prompt functions as a secondary preference queue: earlier position absorbs more uncertain predictions, which means the ordering of branches directly controls which classes are over-predicted.

Reviews remains a near-dead class (9 predictions) in both HC variants. Placing "literature summary" second in the NO branch is not enough to recover it — the YES branch is over-firing on papers that are not clearly interventional, which suppresses the NO pathway throughput for all downstream classes.

### Comparison Against V3

| Metric | V3 | HC Original | HC Reordered |
|---|---|---|---|
| Accuracy | **45.84%** | 38.71% | 40.86% |
| Macro avg F1 | **0.45** | 0.35 | 0.37 |
| Observational recall | 0.28 | 0.34 | **0.46** |
| Meta-analysis predictions | 916 | 253 | 217 |
| Dead class | — | Reviews | Reviews |

V3 remains the best general classifier by accuracy and macro F1. The hierarchical approach trades overall performance for targeted improvement on Observational Studies — the class that is hardest to recover under flat classification because it has no positive surface keywords and no strong pretraining prior. The cost of that improvement is Reviews becoming a dead class in both HC variants, which is a meaningful regression given that Reviews had recall = 0.54 under V3.

Whether this tradeoff is useful depends on downstream requirements. For a benchmark where all classes are weighted equally, V3 is the correct choice. If Observational Studies recall is specifically important, HC Reordered surfaces it more reliably than any other prompt-based approach tested.

One structural insight from the reordering experiment: the order of decision rules inside a hierarchical prompt is not cosmetic. It operates as a secondary preference queue with the same waterfall dynamics observed in the class ablation experiments — earlier rules absorb uncertain predictions that later rules never see.

---

## Error Analysis — V3 (Best Zero-Shot Version)
**Overall accuracy: 46.67% | Total errors: 1018 / 1909**

### Confusion Matrix (Normalized)

```
                       Experimental  Observational  Reviews  Meta-analysis  Case Reports
Experimental Studies           0.27           0.07     0.26           0.39          0.01
Observational Studies          0.09           0.30     0.26           0.34          0.00
Reviews                        0.01           0.02     0.53           0.39          0.05
Meta-analysis                  0.00           0.00     0.06           0.94          0.00
Case Reports                   0.21           0.03     0.10           0.34          0.32
```

The confusion matrix reveals that Meta-analysis is not just the dominant prediction class — it is the dominant error destination for every class in the taxonomy. 39% of true Experimental Studies papers land on D, 34% of Observational Studies, 39% of Reviews, and 34% of Case Reports. No other off-diagonal cell comes close to these values. The semantic prior for Meta-analysis is strong enough to bleed across every boundary simultaneously, including Case Reports — a class with unambiguous single-patient surface signals — which still misfires to D at a 34% rate.

The Experimental/Reviews confusion is the second most significant pattern. 26% of true Experimental Studies are predicted as Reviews and 26% of true Observational Studies are also predicted as Reviews, suggesting the model frequently fails to distinguish between papers that *discuss existing methods* (Reviews) and papers that *apply a method to new data* (Experimental or Observational). This boundary is harder to resolve with keyword-level definitions because both types of abstracts reference prior literature extensively.

### Keyword Slice Analysis

Four keyword-based slices were constructed to isolate model behavior on subpopulations with strong discriminative surface signals.

**slice_pooling** — 433 samples, accuracy 78.75%

```
Meta-analysis          395
Reviews                 33
Observational Studies    3
Experimental Studies     2
```

Papers containing pooling-related keywords are classified correctly at 78.75%. The model's "quantitative statistical combination" definition works reliably when the abstract contains explicit pooling language. The 33 Reviews mispredictions in this slice are the most actionable: these are papers that mention pooling methodology in passing (e.g., describing a prior meta-analysis) but are not themselves meta-analyses — exactly the false positive pattern described in the V3 findings.

**slice_intervention** — 694 samples, accuracy 48.56%

```
Meta-analysis          356
Reviews                162
Experimental Studies   107
Observational Studies   46
Case Reports            23
```

Only 107 of 694 intervention-language papers are correctly predicted as Experimental Studies. 356 are absorbed into Meta-analysis and 162 into Reviews. Intervention language in an abstract does not reliably trigger class A under V3 — papers describing randomized trials frequently use phrases like "we analyzed," "we pooled," or "we reviewed prior trials" that activate the Meta-analysis or Reviews prior instead. This is the single most actionable failure in the V3 error profile: the Experimental Studies definition is being outcompeted at the token level by D and C signals within the same abstract.

**slice_case** — 199 samples, accuracy 56.28%

```
Case Reports           127
Meta-analysis           40
Experimental Studies    25
Reviews                  6
Observational Studies    1
```

Case Reports performs reasonably at 56.28% within this slice. The 40 Meta-analysis mispredictions likely come from case series papers that report aggregate statistics across multiple patients, which surface pooling-adjacent language. The 25 Experimental mispredictions are likely case reports involving a novel procedure — the abstract describes an intervention, triggering class A.

**slice_review** — 742 samples, accuracy 67.65%

```
Meta-analysis          418
Reviews                250
Case Reports            49
Observational Studies   14
Experimental Studies    11
```

Review-language papers are predicted as Meta-analysis 56% of the time and as Reviews 34% of the time. The near-even split confirms the pretraining MeSH-convention conflict documented in the schema note: the model treats "systematic review" as strongly predictive of Meta-analysis regardless of whether statistical pooling is mentioned. The 250 correct Reviews predictions correspond to papers where the abstract explicitly frames the work as a narrative or scoping review without pooling language — the model can distinguish these, but only when the pooling absence is linguistically unambiguous.

### Summary of Error Patterns

The V3 error profile is concentrated on two failure modes. The first is Meta-analysis over-prediction across all classes, driven by a semantic prior that is only partially suppressed by the "quantitative statistical combination" definition. The second is a specific Experimental/Meta-analysis boundary failure where intervention language co-occurs with analytical language ("we pooled," "we combined") in the same abstract, causing the model to resolve the ambiguity in favor of D. Both patterns are consistent with what earlier ablation and bias experiments predicted — prompt-level interventions can reduce but not eliminate a prior this strong.

---
