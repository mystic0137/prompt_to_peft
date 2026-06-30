"""Pipeline CLI for the research framework.

Inference-producing commands (need GPU):
    python -m src.eval download                 # fetch base models
    python -m src.eval primary --model llama    # Phase 2 (cache + primary_results.csv)
    python -m src.eval cross-model              # Phase 7 (V3 across models)

Cached-only commands (CPU; never rerun inference):
    python -m src.eval bootstrap                # Phase 3
    python -m src.eval mcnemar                  # Phase 4
    python -m src.eval failure-modes            # Phase 5
    python -m src.eval consistency              # Phase 8
    python -m src.eval sensitivity              # Phase 6 (needs master-corpus cache)
    python -m src.eval stats-all                # P3+P4+P5+P8 from cache
    python -m src.eval figures                  # Phase 9
    python -m src.eval report                   # Phase 10 + manifest
    python -m src.eval package                  # Phase 11
    python -m src.eval limit-smoke              # tiny end-to-end validation
"""
import argparse


def _csv_list(value):
    return [v.strip() for v in value.split(",") if v.strip()]


def main():
    parser = argparse.ArgumentParser(prog="src.eval")
    sub = parser.add_subparsers(dest="command", required=True)

    p_dl = sub.add_parser("download")
    p_dl.add_argument("--only", type=_csv_list, default=None)

    p_pri = sub.add_parser("primary")
    p_pri.add_argument("--model", default="llama")
    p_pri.add_argument("--limit", type=int, default=None)

    p_cm = sub.add_parser("cross-model")
    p_cm.add_argument("--models", type=_csv_list, default=["llama", "qwen", "gemma"])
    p_cm.add_argument("--limit", type=int, default=None)

    p_pm = sub.add_parser("primary-master")  # Phase 6 prerequisite: V3 over the ~10k corpus
    p_pm.add_argument("--model", default="llama")
    p_pm.add_argument("--limit", type=int, default=None)

    sub.add_parser("bootstrap").add_argument("--model", default="llama")
    sub.add_parser("mcnemar").add_argument("--model", default="llama")
    sub.add_parser("failure-modes").add_argument("--model", default="llama")
    sub.add_parser("consistency")
    sub.add_parser("sensitivity").add_argument("--model", default="llama")
    sub.add_parser("stats-all").add_argument("--model", default="llama")
    sub.add_parser("figures")
    sub.add_parser("report")
    sub.add_parser("package")
    p_smoke = sub.add_parser("limit-smoke")
    p_smoke.add_argument("--limit", type=int, default=25)

    args = parser.parse_args()
    cmd = args.command

    if cmd == "download":
        from src.eval.download_models import download
        download(only=args.only)
    elif cmd == "primary":
        from src.eval.data import load_primary
        from src.eval.phases import phase2_primary
        phase2_primary(df=load_primary(limit=args.limit), model=args.model)
    elif cmd == "cross-model":
        from src.eval.data import load_primary
        from src.eval.phases import phase7_cross_model
        phase7_cross_model(models=tuple(args.models), df=load_primary(limit=args.limit))
    elif cmd == "primary-master":
        # Cache V3 predictions over the master corpus so Phase 6 sensitivity runs
        # entirely on cached predictions (no inference during resampling).
        from src.config import MASTER_DATASET_VERSION
        from src.eval.data import load_master
        from src.eval.runner import run_experiments
        run_experiments([args.model], ["zeroshot_v3"], load_master(limit=args.limit),
                        dataset_version=MASTER_DATASET_VERSION)
    elif cmd == "bootstrap":
        from src.eval.phases import phase3_bootstrap
        phase3_bootstrap(model=args.model)
    elif cmd == "mcnemar":
        from src.eval.phases import phase4_mcnemar
        phase4_mcnemar(model=args.model)
    elif cmd == "failure-modes":
        from src.eval.phases import phase5_failure_modes
        phase5_failure_modes(model=args.model)
    elif cmd == "consistency":
        from src.eval.phases import phase8_consistency
        phase8_consistency()
    elif cmd == "sensitivity":
        from src.eval.phases import phase6_sensitivity
        phase6_sensitivity(model=args.model)
    elif cmd == "stats-all":
        from src.eval.phases import (phase3_bootstrap, phase4_mcnemar,
                                     phase5_failure_modes, phase8_consistency)
        phase3_bootstrap(model=args.model)
        phase4_mcnemar(model=args.model)
        phase5_failure_modes(model=args.model)
        phase8_consistency()
    elif cmd == "figures":
        from src.eval.plots import generate_all
        generate_all()
    elif cmd == "report":
        from src.report.build import build_report
        from src.report.manifest import build_manifest
        build_report()
        build_manifest()
    elif cmd == "package":
        from src.report.package import package
        package()
    elif cmd == "limit-smoke":
        _limit_smoke(args.limit)


def _limit_smoke(limit):
    """Tiny cache-first end-to-end validation: Llama V1/V2/V3 + cross-model on a
    small stratified sample, then all cached-only phases + figures + report."""
    from src.eval.data import load_primary
    from src.eval.phases import (phase2_primary, phase3_bootstrap, phase4_mcnemar,
                                 phase5_failure_modes, phase7_cross_model,
                                 phase8_consistency)
    from src.eval.plots import generate_all
    from src.report.build import build_report
    from src.report.manifest import build_manifest
    from src.report.package import package

    dsv = "smoke_validation"  # separate cache namespace; keeps the real primary cache clean
    df = load_primary(limit=limit)
    prompts = ["zeroshot_v1", "zeroshot_v2", "zeroshot_v3", "fewshot", "hc"]
    phase2_primary(df=df, model="llama", prompts=prompts, dataset_version=dsv)
    phase7_cross_model(models=("llama", "qwen", "gemma"), df=df, dataset_version=dsv)
    phase3_bootstrap(model="llama", prompts=prompts, dataset_version=dsv, n_iter=100)
    phase4_mcnemar(model="llama", dataset_version=dsv)
    phase5_failure_modes(model="llama", prompts=prompts, dataset_version=dsv)
    phase8_consistency(dataset_version=dsv)
    generate_all(prompts=prompts)
    build_report()
    build_manifest()
    package()
    print("\n[limit-smoke] complete")


if __name__ == "__main__":
    main()
