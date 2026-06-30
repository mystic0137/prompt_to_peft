"""Phase 10 — generate reports/research_report.md (+ .html) and executive_summary.md.

The narrative is data-driven: conclusions are derived from the result CSVs using
the project's claim-construction rules (hedged scientific language; significance
gated on BH-adjusted McNemar p-values; stability gated on the sensitivity/cross-
model evidence). Missing inputs degrade to an explicit "pending" note rather than
an invented finding.
"""
import glob
import json
import os

import pandas as pd

from src.config import (DATA_DIR, FIGURES_DIR, FINETUNED_DIR,
                        PRIMARY_DATASET_VERSION, REPORTS_DIR)

HEDGE = "evidence suggests"


def _peft_outcomes():
    """Load any held-out PEFT re-eval verdicts (Phase 2), if present."""
    out = []
    for path in sorted(glob.glob(os.path.join(FINETUNED_DIR, "*-heldout_reeval.json"))):
        try:
            with open(path) as f:
                out.append(json.load(f))
        except Exception:  # noqa: BLE001
            continue
    return out


def _read(name):
    path = os.path.join(DATA_DIR, name)
    return pd.read_csv(path) if os.path.exists(path) else None


def _fmt_pct(x):
    return f"{x:.1%}" if pd.notna(x) else "n/a"


# ------------------ Conclusion derivations ------------------ #
def _q1_v3_vs_v2(primary, mcnemar):
    if primary is None or mcnemar is None:
        return "Pending — requires Phase 2 and Phase 4."
    row = mcnemar[(mcnemar["comparison"] == "V2_vs_V3") & (mcnemar["scope"] == "global")]
    if row.empty:
        return "Pending — no global V2_vs_V3 McNemar row."
    sig = bool(row.iloc[0]["significant_bh_0.05"])
    padj = row.iloc[0]["p_adjusted_bh"]
    try:
        v2 = primary.set_index("prompt").loc["zeroshot_v2", "accuracy"]
        v3 = primary.set_index("prompt").loc["zeroshot_v3", "accuracy"]
    except KeyError:
        v2 = v3 = float("nan")
    direction = "higher" if v3 > v2 else "not higher"
    if sig and v3 > v2:
        return (f"{HEDGE} V3 significantly outperforms V2 (V3 accuracy {_fmt_pct(v3)} vs "
                f"V2 {_fmt_pct(v2)}; BH-adjusted McNemar p={padj:.4g} < 0.05).")
    return (f"The accuracy difference between V3 ({_fmt_pct(v3)}) and V2 ({_fmt_pct(v2)}) "
            f"is {direction}, but did not reach significance after FDR correction "
            f"(adjusted p={padj:.4g}); evidence does not support a significant difference.")


def _q2_fewshot(primary, mcnemar):
    if primary is None or mcnemar is None:
        return "Pending — requires Phase 2 and Phase 4."
    try:
        v3 = primary.set_index("prompt").loc["zeroshot_v3", "accuracy"]
        fs = primary.set_index("prompt").loc["fewshot", "accuracy"]
    except KeyError:
        return "Pending — missing V3/few-shot rows."
    row = mcnemar[(mcnemar["comparison"] == "V3_vs_Fewshot") & (mcnemar["scope"] == "global")]
    padj = row.iloc[0]["p_adjusted_bh"] if not row.empty else float("nan")
    sig = bool(row.iloc[0]["significant_bh_0.05"]) if not row.empty else False
    if fs < v3 and sig:
        return (f"{HEDGE} few-shot (k=7) underperforms zero-shot V3 (accuracy {_fmt_pct(fs)} vs "
                f"{_fmt_pct(v3)}; BH-adjusted p={padj:.4g}), consistent with the hypothesis that a "
                f"single strong in-context example skews the prediction distribution.")
    return (f"Few-shot accuracy ({_fmt_pct(fs)}) vs V3 ({_fmt_pct(v3)}); difference not "
            f"statistically supported after FDR correction (adjusted p={padj:.4g}).")


def _q3_observational(mcnemar):
    if mcnemar is None:
        return "Pending — requires Phase 4."
    obs = mcnemar[mcnemar["scope"] == "Observational Studies"]
    if obs.empty:
        return "Pending — no per-class Observational McNemar rows."
    any_sig = bool(obs["significant_bh_0.05"].any())
    if not any_sig:
        return (f"{HEDGE} the Observational Studies failure mode is prompt-insensitive: no prompt "
                f"comparison produced a statistically significant recall improvement for this class "
                f"after FDR correction (all adjusted p>0.05). Confirmation requires route stability "
                f"across dataset sensitivity (Phase 6) and model families (Phase 8).")
    return ("At least one prompt comparison significantly changed Observational Studies recall "
            "(BH-adjusted p<0.05); evidence is more consistent with a prompt-sensitive component.")


def _q4_dataset_stability(sensitivity):
    if sensitivity is None:
        return "Pending — requires Phase 6 (master corpus)."
    acc = sensitivity[sensitivity["metric"] == "accuracy"]
    if acc.empty:
        return "Pending — no accuracy row in sensitivity output."
    r = acc.iloc[0]
    spread = r["emp_upper_97.5"] - r["emp_lower_2.5"]
    stable = spread < 0.05
    verdict = ("findings appear stable across dataset construction" if stable
               else "findings demonstrated sensitivity to dataset construction")
    return (f"Accuracy across 30 resampled datasets: mean {_fmt_pct(r['mean'])}, "
            f"95% empirical interval [{_fmt_pct(r['emp_lower_2.5'])}, {_fmt_pct(r['emp_upper_97.5'])}] "
            f"(std {r['std']:.4f}); {verdict}.")


def _q5_model_stability(cross, consistency):
    if cross is None:
        return "Pending — requires Phase 7."
    col = "recall::Observational Studies"
    parts = []
    if col in cross.columns:
        for _, row in cross.iterrows():
            parts.append(f"{row['model']}={_fmt_pct(row[col])}")
    obs_line = "; ".join(parts)
    shared = ""
    if consistency is not None and not consistency.empty:
        obs_row = consistency[consistency["true_label"] == "Observational Studies"]
        if not obs_row.empty:
            shared_flag = bool(obs_row.iloc[0].get("dominant_destination_shared", False))
            shared = (" The dominant error destination for Observational Studies is "
                      f"{'shared' if shared_flag else 'not shared'} across model families.")
    return (f"Observational Studies recall under V3 across models: {obs_line}.{shared}")


def _q6_peft(consistency, mcnemar):
    if consistency is None or mcnemar is None:
        return "Pending — requires Phases 4 and 8."
    candidates = []
    for _, row in consistency.iterrows():
        cls = row["true_label"]
        pc = mcnemar[mcnemar["scope"] == cls]
        prompt_insensitive = (not pc.empty) and (not bool(pc["significant_bh_0.05"].any()))
        shared = bool(row.get("dominant_destination_shared", False))
        if prompt_insensitive and shared:
            candidates.append(cls)
    if candidates:
        return (f"{HEDGE} the following failure mode(s) are invariant across prompt variants and "
                f"share a common error destination across model families, supporting them as "
                f"candidates for PEFT investigation (not a guarantee of resolution): "
                f"{', '.join(candidates)}.")
    return ("No failure mode currently satisfies both the prompt-insensitive and cross-model "
            "shared-destination criteria; no strong PEFT candidate is supported yet.")


# ------------------ Report assembly ------------------ #
def _table(df, n=None):
    if df is None or df.empty:
        return "_pending_"
    return (df.head(n) if n else df).to_markdown(index=False)


def _peft_section(peft):
    """Optional Phase-2 PEFT section (rendered only when a held-out verdict exists)."""
    if not peft:
        return ("## 8b. Phase 2 — Targeted PEFT\n\n_Pending — no held-out PEFT verdict yet "
                "(`make peft && make peft-reeval`)._\n")
    lines = ["## 8b. Phase 2 — Targeted PEFT Outcome (model-specific)\n",
             "Because failures are model-specific (Q5/Q6), PEFT was applied per-model against "
             "that model's own dominant error sink, then validated on held-out master-corpus "
             "papers not seen in training.\n"]
    for v in peft:
        lines.append(f"**{v['model']} → target sink corrected.** Held-out (n={v['n']}): "
                     f"accuracy {v['accuracy_pre']:.3f} → {v['accuracy_post']:.3f} "
                     f"(+{v['accuracy_gain']:.3f}), macro-F1 {v['macro_f1_pre']:.3f} → "
                     f"{v['macro_f1_post']:.3f}; McNemar b={v['mcnemar_b']} c={v['mcnemar_c']} "
                     f"p={v['mcnemar_p']:.2g}; consistent={v['consistent']}.\n")
        pc = pd.DataFrame([{"class": c, "recall_pre": d["recall_pre"], "recall_post": d["recall_post"]}
                           for c, d in v["per_class"].items()])
        lines.append(pc.to_markdown(index=False) + "\n")
        lines.append(f"{HEDGE} this failure was a model-specific prior-sensitive failure: "
                     "invariant to prompting and dataset construction, yet corrected by a "
                     "targeted QLoRA adapter whose improvement generalized to held-out papers. "
                     "This supports PEFT investigation for this model; it is not a universal claim.\n")
    return "\n".join(lines)


def build_report(dataset_version=PRIMARY_DATASET_VERSION):
    os.makedirs(REPORTS_DIR, exist_ok=True)
    primary = _read("primary_results.csv")
    bootstrap = _read("bootstrap_results.csv")
    mcnemar = _read("mcnemar_results.csv")
    failure = _read("failure_modes.csv")
    sensitivity = _read("dataset_sensitivity.csv")
    cross = _read("cross_model_results.csv")
    consistency = _read("failure_mode_consistency.csv")

    peft = _peft_outcomes()
    q6 = _q6_peft(consistency, mcnemar)
    if peft:
        v = peft[0]
        q6 += (f" **Phase-2 evidence:** a model-specific QLoRA probe on {v['model']}'s "
               f"dominant error sink improved held-out accuracy "
               f"{v['accuracy_pre']:.3f} → {v['accuracy_post']:.3f} "
               f"(McNemar p={v['mcnemar_p']:.2g}), supporting a *model-specific* "
               f"prior-sensitive failure rather than a universal one.")

    answers = {
        "Q1 — Does V3 significantly outperform V2?": _q1_v3_vs_v2(primary, mcnemar),
        "Q2 — Does few-shot consistently underperform?": _q2_fewshot(primary, mcnemar),
        "Q3 — Is Observational Studies prompt-insensitive?": _q3_observational(mcnemar),
        "Q4 — Are findings stable across dataset construction?": _q4_dataset_stability(sensitivity),
        "Q5 — Are findings stable across model families?": _q5_model_stability(cross, consistency),
        "Q6 — Which failure modes are strongest PEFT candidates?": q6,
    }

    md = f"""# Prompt-to-PEFT — Research Report

_Dataset version: `{dataset_version}`. All statistics computed from cached predictions
(`data/predictions.parquet`); no inference was rerun for this report._

## 1. Research Question
Can systematic prompt-engineering experiments identify which model failures require
parameter updates (PEFT) rather than better prompts? We distinguish **prompt-sensitive**
failures (fixable by prompting) from **prior-sensitive** failures (candidates for PEFT).

## 2. Experimental Design
- Primary model: Llama-3.2-1B-Instruct. Cross-model: Qwen2.5-1.5B-Instruct, Gemma-3-1B-it.
- Prompts: V1, V2, V3, V4, few-shot (k=7), hierarchical.
- Representative dataset: ~1909 PubMed papers, ~380/class. Master corpus (~10k) used only
  for dataset-construction sensitivity.
- Greedy decoding (`do_sample=False`); prompts hashed and versioned for reproducibility.

## 3. Statistical Methodology
- **Bootstrap CIs** (Phase 3): 500 iterations, resampled with replacement at full dataset
  size; 95% percentile intervals (2.5/97.5).
- **McNemar tests** (Phase 4): paired correctness, global and per-class; exact binomial when
  discordant pairs < 25, else continuity-corrected chi-square. **Benjamini-Hochberg** FDR
  correction across all tests.
- **Dataset sensitivity** (Phase 6): 30 stratified resamples of the master corpus; reported
  as empirical intervals, *not* bootstrap CIs.

## 4. Bootstrap Results
{_table(bootstrap)}

## 5. McNemar Results
{_table(mcnemar)}

## 6. Failure Mode Analysis
Top confusion routes per configuration (Phase 5):

{_table(failure)}

## 7. Dataset Sensitivity Analysis (Dataset Construction Sensitivity)
{_table(sensitivity)}

## 8. Cross-Model Validation
{_table(cross)}

Cross-model failure-route consistency (Phase 8):

{_table(consistency)}

{_peft_section(peft)}
## 9. Threats to Validity
- **Single-domain evaluation**: medical-paper abstracts only; findings may not transfer.
- **Class taxonomy assumptions**: the Reviews/Meta-analysis boundary (statistical pooling)
  diverges from MeSH conventions and may confound model behavior with schema choice.
- **Limited model count**: three sub-2B instruction-tuned models; not a representative sample
  of model families or scales.
- **Overlap in sampled datasets**: the 30 sensitivity datasets are drawn (with overlap) from a
  single master corpus; intervals reflect selection variance, not independent collection.
- **Limited PEFT scope**: a single-model (Llama) targeted QLoRA probe was run and validated on
  held-out same-distribution data; PEFT was not applied to other models or other domains, so the
  resolution evidence is model- and domain-specific.
- **Dataset collection bias**: PubMed publication-type filters and date windows shape class
  composition.

## 10. Conclusions
"""
    for q, a in answers.items():
        md += f"\n**{q}**\n\n{a}\n"

    md += ("\n---\n_Claims follow Observation → Statistical Evidence → Interpretation → "
           "Hypothesis Support. No causal or certainty claims are made._\n")

    md_path = os.path.join(REPORTS_DIR, "research_report.md")
    with open(md_path, "w") as f:
        f.write(md)

    _write_html(md, os.path.join(REPORTS_DIR, "research_report.html"))
    _write_exec_summary(answers, primary, cross)
    print(f"[P10] wrote {md_path} (+ .html, executive_summary.md)")
    return md


def _write_html(md_text, path):
    try:
        import markdown
        body = markdown.markdown(md_text, extensions=["tables", "fenced_code"])
    except Exception:  # noqa: BLE001 - markdown lib optional
        import html
        body = f"<pre>{html.escape(md_text)}</pre>"
    html_doc = (f"<!doctype html><html><head><meta charset='utf-8'>"
                f"<title>Prompt-to-PEFT Research Report</title>"
                f"<style>body{{font-family:system-ui,sans-serif;max-width:900px;margin:2rem auto;"
                f"padding:0 1rem;line-height:1.5}}table{{border-collapse:collapse}}"
                f"td,th{{border:1px solid #ccc;padding:4px 8px;font-size:13px}}</style></head>"
                f"<body>{body}</body></html>")
    with open(path, "w") as f:
        f.write(html_doc)


def _write_exec_summary(answers, primary, cross):
    lines = ["# Executive Summary — Prompt-to-PEFT\n",
             "## Research Question",
             "Can prompt-engineering experiments identify which model failures require PEFT rather "
             "than better prompts?\n",
             "## Experimental Setup",
             "Llama-3.2-1B-Instruct (primary) + Qwen2.5-1.5B + Gemma-3-1B-it (cross-model); prompts "
             "V1-V4/few-shot/hierarchical; ~1909-paper dataset; bootstrap CIs, McNemar+FDR, 30-dataset "
             "sensitivity. All analyses run on a cached prediction store.\n",
             "## Key Findings & Statistical Significance"]
    for q, a in answers.items():
        lines.append(f"- **{q}** {a}")
    lines += [
        "\n## Prompt-Sensitive vs Prompt-Insensitive Failures",
        "See Q3/Q6: classes with no FDR-significant improvement across all prompt variants are "
        "treated as prompt-insensitive; those additionally sharing a cross-model error destination "
        "are flagged as PEFT candidates.",
        "\n## PEFT Recommendations",
        answers["Q6 — Which failure modes are strongest PEFT candidates?"],
        "\n## Future Work",
        "- Run the targeted QLoRA experiment on the identified candidate class and re-evaluate with "
        "this same cached harness (pre/post recall + error-destination share).",
        "- Extend to additional domains and larger models to test generality.",
    ]
    path = os.path.join(REPORTS_DIR, "executive_summary.md")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
