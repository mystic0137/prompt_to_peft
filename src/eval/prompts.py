"""Prompts and answer extractors, kept verbatim from the experiment notebook.

Wording is intentionally unchanged so harness results stay comparable to the
documented numbers in notes/experimental/. If you change a prompt here, treat it
as a new experiment version rather than editing an existing one.
"""
import re

from src.config import LABEL_MAP

VALID_NAMES = list(LABEL_MAP.values())


# ------------------ Answer extractors ------------------ #
def extract_answer_v1(output_text: str) -> str:
    """V1 free-text output: <answer>...</answer> tag, with a keyword fallback."""
    match = re.search(r"<answer>(.*?)</answer>", output_text, re.DOTALL | re.IGNORECASE)
    if match:
        candidate = match.group(1).strip()
        # Normalise to a canonical class name when possible.
        for name in VALID_NAMES:
            if name.lower() == candidate.lower():
                return name
        # Tag present but content not an exact class name: try substring match.
        for name in VALID_NAMES:
            if name.lower() in candidate.lower():
                return name
        return candidate or "Unknown"

    for name in VALID_NAMES:
        if name.lower() in output_text.lower():
            return name
    return "Unknown"


def extract_label(output_text: str) -> str:
    """Letter-constrained output: 'Answer: <A-E>' -> canonical class name."""
    match = re.search(r"Answer:\s*([A-E])", output_text)
    return LABEL_MAP.get(match.group(1)) if match else "Unknown"


# ------------------ Class definition blocks ------------------ #
# Concise (V3) definitions reused by fewshot and hierarchical prompts.
_CLASS_BLOCK_CONCISE = """A - Experimental Studies:
Interventional studies where researchers assign treatments (e.g., randomized trials)

B - Observational Studies:
No intervention, only observation of outcomes (cohort, case-control)

C - Reviews:
Summary of existing literature without statistical pooling

D - Meta-analysis:
Systematic review with quantitative statistical combination of results

E - Case Reports:
Single or few patient cases"""


# ------------------ Zero-shot system prompts ------------------ #
SYSTEM_V1 = """
You are a medical research assistant.
Categorize the following PubMed paper into exactly one of these five categories. Using title and abstract provided:

1) Experimental Studies

2) Observational Studies

3) Reviews

4) Meta-analysis

5) Case Reports

Output only category name
DONT include category number
Output format: "<answer>output here</answer>" tags.
"""

SYSTEM_V2 = """
You are a medical research classifier.

You MUST choose exactly ONE option:

A - Experimental Studies
B - Observational Studies
C - Reviews
D - Meta-analysis
E - Case Reports

---
Task:
Find useful information in title and abstract to help classify paper into one of 5 classes given.
Output only one class which you are highly confident about.

---
Rules:
Follow given output structure and match output structure with example given

Output format:
Answer: <Class label:(A/B/C/D/E)>
"""

SYSTEM_V3 = f"""
You are a medical research classifier.

Definitions:

{_CLASS_BLOCK_CONCISE}

---
Task:
Find useful information in title and abstract to help classify paper into one of 5 classes given.
Output only one class which you are highly confident about.

---
Rules:
Follow given output structure and match output structure with example given

Output format:
Answer: <Class label:(A/B/C/D/E)>
"""

SYSTEM_V4 = """

You are a medical research classifier.

Definitions:

A - Experimental Studies:
Researchers actively assign an intervention (drug, procedure, or treatment) to participants.
Includes RCTs, non-randomized clinical trials, comparative treatment studies, and multicenter trials.

B - Observational Studies:
Researchers observe outcomes without assigning any intervention.
Includes observational cohort studies and evaluation studies that measure but do not control exposure.

C - Reviews:
Summarizes findings from previously published studies without collecting new data and without statistically pooling results.
Includes narrative reviews, systematic reviews, and scoping reviews.

D - Meta-analysis:
Statistically combines quantitative results from multiple studies into a pooled estimate.
Distinguished from Reviews by the presence of explicit statistical aggregation across studies.

E - Case Reports:
Describes clinical findings from one or a small number of individual patients.
No comparison group and no statistical analysis.

Note: A systematic review WITHOUT statistical pooling → C (Reviews)
      A systematic review WITH statistical pooling → D (Meta-analysis)

---
Task:
Find useful information in title and abstract to help classify paper into one of 5 classes given.
Output only one class which you are highly confident about.

---
Rules:
Follow given output structure and match output structure with example given

Output format:
Answer: <Class label:(A/B/C/D/E)>
"""


# ------------------ Few-shot ------------------ #
SYSTEM_FEWSHOT = f"""
You are a medical research classifier.

Definitions:

{_CLASS_BLOCK_CONCISE}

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

FEWSHOT_EXAMPLES = """
Examples:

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
"""


def fewshot_user_prompt(examples: str, title: str, abstract: str) -> str:
    return examples + f"---\n\nNow classify\nQuery\nTitle: {title}\nAbstract: {abstract}\nYour output:\nAnswer:"


# ------------------ Hierarchical ------------------ #
SYSTEM_HC = f"""
You are a medical research classifier.

Definitions:

{_CLASS_BLOCK_CONCISE}

---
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

---
Rules:
Follow given output structure and match output structure with examples given

Output format:
Answer: <Class label:(A/B/C/D/E)>
"""

SYSTEM_HC_REORDERED = f"""
You are a medical research classifier.

Definitions:

{_CLASS_BLOCK_CONCISE}

---
Task:
First, determine:
Does the study assign an intervention? (YES or NO)

Then decide final class:

If YES → A

If NO:

- single/few patients → E
- literature summary → C
- statistical pooling → D
- otherwise → B

---
Rules:
Follow given output structure and match output structure with examples given

Output format:
Answer: <Class label:(A/B/C/D/E)>
"""


# ------------------ Bias-check (shuffled class block) ------------------ #
# Per-class (letter, description) tuples used to build a class block in a
# randomized order, isolating class-listing position effects.
CLASS_TUPLES = [
    ("A", "Experimental Studies:\nInterventional studies where researchers assign treatments"),
    ("B", "Observational Studies:\nNO intervention, only observation of outcomes"),
    ("C", "Reviews:\nSummary of existing literature with NO statistical pooling"),
    ("D", "Meta-analysis:\nSystematic review WITH statistical combination of results"),
    ("E", "Case Reports:\nSingle or few patient cases"),
]

_BIAS_BASE_PROMPT = """
You are a medical research classifier.

Definitions:

Classes:
{classes_block}

---
Task:
Find useful information in title and abstract to help classify paper into one of 5 classes given.
Output only one class which you are highly confident about.
---
Rule:
Follow given output structure

Output format:
Answer: <Class label:(A/B/C/D/E)>
"""


def build_class_block(class_tuples) -> str:
    return "\n".join(f"{label} - {desc}" for label, desc in class_tuples)


def bias_system_prompt(class_tuples) -> str:
    return _BIAS_BASE_PROMPT.format(classes_block=build_class_block(class_tuples))
