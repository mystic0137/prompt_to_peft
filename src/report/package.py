"""Phase 11 — assemble the research/ bundle from generated artifacts.

Copies data/, figures/, reports/, metadata/, logs/ into research/ so a future
researcher can reproduce every statistic and figure from the bundle without
rerunning model inference. The prediction cache is included as the data source.
"""
import os
import shutil

from src.config import (DATA_DIR, FIGURES_DIR, LOGS_DIR, METADATA_DIR,
                        REPORTS_DIR, RESEARCH_DIR)


def package(out_dir=RESEARCH_DIR):
    os.makedirs(out_dir, exist_ok=True)
    mapping = {
        "data": DATA_DIR,
        "figures": FIGURES_DIR,
        "reports": REPORTS_DIR,
        "metadata": METADATA_DIR,
        "logs": LOGS_DIR,
    }
    copied = []
    for sub, src in mapping.items():
        dst = os.path.join(out_dir, sub)
        if os.path.exists(src):
            if os.path.exists(dst):
                shutil.rmtree(dst)
            shutil.copytree(src, dst)
            copied.append(sub)
        else:
            os.makedirs(dst, exist_ok=True)

    readme = os.path.join(out_dir, "README.md")
    with open(readme, "w") as f:
        f.write(
            "# Research Bundle — Prompt-to-PEFT\n\n"
            "Reproducible artifacts. All statistics derive from `data/predictions.parquet`.\n\n"
            "- `data/` — prediction cache + per-phase result CSVs\n"
            "- `figures/` — Phase 9 visualizations\n"
            "- `reports/` — research report (md/html) + executive summary\n"
            "- `metadata/` — experiment manifest (versions, prompt hashes, params)\n"
            "- `logs/` — run logs\n\n"
            "Re-run statistical analyses without inference:\n"
            "`python -m src.eval stats-all && python -m src.eval report && python -m src.eval package`\n"
        )
    print(f"[P11] packaged {copied} -> {out_dir}")
    return out_dir
