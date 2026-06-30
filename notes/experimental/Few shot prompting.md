# Few-Shot Prompting — Experimentation Notes

> **Provenance:** original single-model (Llama) exploration from the prompting notebook.
> Numbers (e.g. few-shot 27.71%, V3 ceiling 45.84%) are a faithful record of that run and
> are left unchanged. The cache-first framework reproduced the qualitative finding
> (few-shot ≈0.251 ≪ V3 ≈0.436, McNemar adj. p≈1e-64) across three models — see
> `notes/experimental/Multi-model preliminary observations.md` and `reports/research_report.md`.

**Task:** 5-class classification of PubMed papers (title + abstract)  
**Dataset:** 1909 samples (91 duplicates and cross-labeled samples removed from original 2000), ~380 per class  
**Model:** Meta-Llama-3.2-1B-Instruct 
**Controls:** temperature=0, do_sample=False across all experiments  
**Zero-shot ceiling:** V3 = 45.84% | Random chance = 20%

---

## Setup

### System Prompt

The few-shot prompt was structurally complete from the start — Task/Rules/Output format sections were present before the structural equivalence issue was identified in zero-shot versions. This is why restructuring zero-shot prompts produced gains of 10–27 points while the same change had negligible effect on few-shot results (~0.1% delta): there was nothing structurally deficient to fix.

```
You are a medical research classifier.

Given classes and their meanings

Classes:
A - Experimental Studies:
Interventional studies where researchers assign treatments

B - Observational Studies:
NO intervention, only observation of outcomes

C - Reviews:
Summary of existing literature with NO statistical pooling

D - Meta-analysis:
Systematic review WITH statistical combination of results

E - Case Reports:
Single or few patient cases

---
Task:
Find useful information in title and abstract to help classify paper into one of 5 classes given.
Output only one class which you are highly confident about.
---
Rule:
Follow given output structure and match output structure with examples given

Output format:
Answer: <Class label:(A/B/C/D/E)>
```

### Few-Shot Examples (k=7)

Distribution is asymmetric: 1×A, 2×B, 2×C, 1×D, 1×E. The extra B and C examples were deliberately added to target persistent dead-class failures observed in zero-shot, specifically Observational Studies and Reviews. The strategy produced visible signal recovery in some runs but not enough to qualify as statistically meaningful.

Abstracts were reduced to the minimum viable discriminative signal. Full abstracts introduce token overhead that degrades prediction quality for this task, so each example retains only the study design indicator and the feature that separates it from its nearest-neighbor class.

```
Query:
Title: PRP in Diabetic Foot Ulcers
Abstract: Patients were assigned to treatment groups in an interventional study.
Your output:
Answer: A

Query:
Title: Occupational Noise and Hearing Outcomes
Abstract: Observational study with no intervention; outcomes measured.
Your output:
Answer: B

Query:
Title: Voice Disorder Questionnaire Study
Abstract: Observational comparison of participants; no treatment applied.
Your output:
Answer: B

Query:
Title: Cochlear Implant Activation Review
Abstract: Literature review summarizing existing studies; no statistical pooling.
Your output:
Answer: C

Query:
Title: Dementia Caregiver Grief Review
Abstract: Scoping review summarizing literature; no new data or pooling.
Your output:
Answer: C

Query:
Title: Diabetic Retinopathy in Asia
Abstract: Meta-analysis combining studies with statistical pooling.
Your output:
Answer: D

Query:
Title: Tracheoesophageal Fistula Case
Abstract: Single patient case with clinical findings.
Your output:
Answer: E
```

---

## Experiment Log

### Few-Shot Baseline — All 5 Classes

**Accuracy: 27.71%** ← 18.13 points below zero-shot V3

|Prediction|Count|
|---|---|
|Meta-analysis|1720|
|Case Reports|143|
|Reviews|44|
|Observational Studies|2|

```
                       precision  recall  f1-score  support
 Experimental Studies       0.00    0.00      0.00      390
Observational Studies       1.00    0.01      0.01      388
              Reviews       1.00    0.11      0.20      397
        Meta-analysis       0.21    1.00      0.34      358
         Case Reports       0.87    0.33      0.48      376
```

Meta-analysis absorbs 90.1% of all predictions. Experimental Studies receives zero correct predictions. Observational Studies and Reviews both hit precision = 1.00 — when the model does predict them, it is right — but recall is near-zero because it almost never predicts them. The few-shot setup, despite having more information than zero-shot V2 (which scored 41.02%), performs 13 points worse.

The definition quality is not the cause. Retesting with identical V3 definitions substituted into the few-shot prompt produced 28.29%, statistically indistinguishable from 27.71%. The gap versus zero-shot V3 is instead explained by the Meta-analysis example actively competing against the definitions. "Meta-analysis combining studies with statistical pooling" is the most discriminatively worded example in the block, and the model latches onto it as the dominant classification pattern. In zero-shot V3, the definitions distribute signal across all five classes relatively evenly. In few-shot, that balance is disrupted by a single strong example.

---

## Class Ablation Experiments

To test whether the collapse hierarchy observed in zero-shot persists when examples are present, classes were removed incrementally alongside their corresponding examples. Prompt structure and remaining examples stayed identical across ablations.

### Ablation 1 — Remove D (Meta-analysis)

**Accuracy: 35.99%** | Remaining classes: A, B, C, E

|Prediction|Count|
|---|---|
|Reviews|1000|
|Experimental Studies|761|
|Case Reports|145|
|Observational Studies|3|

```
                       precision  recall  f1-score  support
 Experimental Studies       0.32    0.62      0.42      390
Observational Studies       1.00    0.01      0.02      388
              Reviews       0.31    0.78      0.45      397
        Meta-analysis       0.00    0.00      0.00      358
         Case Reports       0.90    0.35      0.50      376
```

With Meta-analysis removed, collapse shifts to Reviews at 52.4%. Experimental Studies recall recovers to 0.62 — its best result anywhere in the few-shot experiments. Observational Studies remains at near-zero recall despite being one of two remaining classes with examples. The waterfall to C confirms the preference queue is operating identically to zero-shot conditions.

---

### Ablation 2 — Remove D + C (Meta-analysis + Reviews)

**Accuracy: 24.67%** | Remaining classes: A, B, E

|Prediction|Count|
|---|---|
|Experimental Studies|1783|
|Case Reports|75|
|Observational Studies|50|
|Unknown|1|

```
                       precision  recall  f1-score  support
 Experimental Studies       0.22    0.99      0.35      390
Observational Studies       0.44    0.06      0.10      388
              Reviews       0.00    0.00      0.00      397
        Meta-analysis       0.00    0.00      0.00      358
         Case Reports       0.85    0.17      0.28      376
```

Collapse shifts to Experimental Studies at 93.4%. Observational Studies shows its marginally best recall of 0.06 across all few-shot runs, though this is not operationally useful. Rather than distributing across B and E, predictions pile almost entirely onto A — the next class in the preference queue.

---

### Ablation 3 — Remove D + C + A (Meta-analysis + Reviews + Experimental Studies)

**Accuracy: 27.40%** | Remaining classes: B, E

|Prediction|Count|
|---|---|
|Observational Studies|1735|
|Case Reports|171|
|Unknown|3|

```
                       precision  recall  f1-score  support
 Experimental Studies       0.00    0.00      0.00      390
Observational Studies       0.22    0.99      0.36      388
              Reviews       0.00    0.00      0.00      397
        Meta-analysis       0.00    0.00      0.00      358
         Case Reports       0.80    0.36      0.50      376
```

With only B and E remaining, Observational Studies dominates at 90.9%. Case Reports holds at precision = 0.80, recall = 0.36 — consistent with every other experiment in this series. It fires reliably when the surface signal is strong but never becomes a fallback class.

---

### Ablation Summary — Preference Queue

```
D (Meta-analysis) → C (Reviews) → A (Experimental Studies) → B (Observational Studies)
```

|Ablation|Dominant Class|Accuracy|Collapse %|
|---|---|---|---|
|All classes|D — Meta-analysis|27.71%|90.1%|
|Remove D|C — Reviews|35.99%|52.4%|
|Remove D, C|A — Experimental Studies|24.67%|93.4%|
|Remove D, C, A|B — Observational Studies|27.40%|90.9%|

The sequence is identical to the zero-shot ablation results. Examples did not alter the ordering, did not reduce the severity of collapse at any tier, and did not prevent the waterfall when the dominant class was removed. The preference queue is a property of the model's pretraining prior, not something that prompt format or in-context examples can reorganize.

---

## Bias Experiments

### Experiment 1 — Class Order Shuffled, Examples Fixed

**Accuracy: 26.19%**

```python
shuffled = classes[:]
random.shuffle(shuffled)
{"role": "system", "content": generate_prompt()},
{"role": "user", "content": build_user_prompt(examples, title, abstract)}
```

|Prediction|Count|
|---|---|
|Meta-analysis|1703|
|Case Reports|149|
|Reviews|49|
|Experimental Studies|5|
|Observational Studies|3|

```
                       precision  recall  f1-score  support
 Experimental Studies       0.00    0.00      0.00      390
Observational Studies       0.67    0.01      0.01      388
              Reviews       0.76    0.09      0.17      397
        Meta-analysis       0.21    1.00      0.35      358
         Case Reports       0.70    0.28      0.40      376
```

Letter-to-label assignments (A=Experimental, B=Observational, etc.) were kept fixed — only the listed order of classes in the prompt was randomized across runs. Meta-analysis still dominates at 89.2%, and overall accuracy (26.19%) is statistically equivalent to the baseline. There is no meaningful positional bias for class listing order. The D preference is driven by the semantic content of "statistical combination of results," not by where in the list the class appears.

---

### Experiment 2 — Examples Order Shuffled, Classes Fixed

**Accuracy: 28.92%**

```python
random.shuffle(examples)
{"role": "system", "content": system_prompt_fewshot},
{"role": "user", "content": build_user_prompt(shuffle_examples(examples), title, abstract)}
```

|Prediction|Count|
|---|---|
|Meta-analysis|1518|
|Experimental Studies|208|
|Reviews|101|
|Case Reports|59|
|Observational Studies|19|
|Unknown|4|

```
                       precision  recall  f1-score  support
 Experimental Studies       0.26    0.14      0.18      390
Observational Studies       0.63    0.03      0.06      388
              Reviews       0.78    0.20      0.32      397
        Meta-analysis       0.23    0.99      0.38      358
         Case Reports       0.88    0.14      0.24      376
```

Shuffling example order dropped Meta-analysis predictions from 1720 to 1518 and moved 1–2 points of accuracy. The effect is real but small. When the Meta-analysis example lands later in the block, its recency pull draws fewer predictions toward D — but the semantic prior is strong enough that the collapse persists regardless. The practical takeaway is to avoid placing the D example last when constructing few-shot blocks.

---

## Bias Priority Ordering

Taken together, the zero-shot structural analysis and these bias experiments establish a clear effect hierarchy:

```
Instruction clarity >> Semantic prior (mode collapse) >> Example recency bias >> Class position bias
```

The zero-shot findings proved that instruction clarity is the dominant driver — +27 points from task framing alone. The semantic prior maintains the collapse hierarchy independent of prompt format, as confirmed by the identical ablation sequences across zero-shot and few-shot conditions. Example recency bias contributes a measurable but weak second-order effect (~1–2 points). Class listing order has no meaningful impact.

---

## Key Findings

Few-shot underperforms zero-shot V3 by roughly 18 points (27.71% vs 45.84%), and the gap is not explained by definition quality. Substituting identical V3 definitions into the few-shot prompt produced 28.29% — the same result. The culprit is the Meta-analysis example itself, which injects a strong discriminative signal that partially overrides the balanced grounding the definitions provide. Definitions alone (zero-shot V3) outperform definitions plus examples (few-shot baseline) because the example set skews the prediction distribution rather than redistributing it.

The class ablation sequence D→C→A→B is identical under both zero-shot and few-shot conditions, which rules out any prompt-level explanation for the hierarchy. It is a feature of the model's pretraining prior, and in-context examples at k=7 have no meaningful effect on its ordering or severity. The only class that reliably breaks from this pattern is Case Reports, which maintains high precision (0.80–0.92) across every configuration without becoming a fallback — it fires only when the surface signal is unambiguous.

Two examples for Observational Studies and two for Reviews were not sufficient to revive either dead class. Observational Studies in particular is resistant because its definition is negative ("no intervention"), its pretraining prior is weak, and there are no high-salience surface keywords to match against. Prompt-based approaches appear to have reached their practical limit for this class.

---
