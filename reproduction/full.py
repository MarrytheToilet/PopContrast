"""Run PopContrast from data preparation through training, evaluation and replay."""

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

from experiments.benchmark.run import RECIPES, command
from experiments.benchmark.settings import PRIMARY_RUNS
from .quick import FIXED, ROOT, SEARCH, report, write_csv

GENREC = ROOT / "genrec"
AMAZON = ("beauty", "clothing", "sports", "toys")
DATA = ROOT / "results/benchmark/data"
BACKBONES = {
    "Qwen2.5-1.5B": "Qwen/Qwen2.5-1.5B",
    "Qwen2.5-3B-Instruct": "Qwen/Qwen2.5-3B-Instruct",
    "SmolLM2-360M": "HuggingFaceTB/SmolLM2-360M",
}


def inventory(suite, dataset, recipes):
    runs = list(PRIMARY_RUNS if suite == "all" else FIXED.values())
    search = list(SEARCH) if suite in ("paper", "all", "isd") else []
    if suite == "isd":
        runs = []
    elif suite in ("tiger", "lm"):
        runs = [r for r in runs if r.startswith("lcrec_") == (suite == "lm")]
    if dataset:
        runs = [r for r in runs if split(recipes[r]) == dataset]
        search = [s for s in search if s.lower() == dataset]
    return runs, search


def split(recipe):
    return (recipe["training"] or recipe["evaluation"])["split"]


def checkpoint(ds):
    return GENREC / "out/tiger/amazon" / ds / "best_model.pt"


def preparation(datasets, encoder):
    """Only create missing inputs. A prepared original split ties its prior to one checkpoint."""
    for ds in sorted(datasets):
        bundle = DATA / f"{ds}.npz"
        meta = bundle.with_suffix(".json")
        if bundle.is_file() and meta.is_file():
            continue
        if bundle.exists() or meta.exists():
            raise ValueError(
                f"Incomplete split {ds}. Restore its matching .npz and .json together."
            )
        if ds not in AMAZON:
            yield (
                ROOT,
                [sys.executable, "-m", "experiments.benchmark.prepare_extended", "--datasets", ds],
                {},
            )
            continue
        ckpt = checkpoint(ds)
        rqvae = ckpt.parent / "rqvae/checkpoint_epoch_4999.pt"
        cache = ROOT / f"results/cache_scores_{ds}.pt"
        if (ckpt.exists() and not rqvae.exists()) or (cache.exists() and not ckpt.exists()):
            raise ValueError(
                f"Missing upstream artifact for {ds}. Restore matching RQ-VAE, TIGER and score cache."
            )
        for kind, target in (("rqvae", rqvae), ("tiger", ckpt)):
            if not target.exists():
                yield (
                    GENREC,
                    [
                        sys.executable,
                        f"genrec/trainers/{kind}_trainer.py",
                        f"config/tiger/amazon/{kind}.gin",
                        "--split",
                        ds,
                        "--gin",
                        f"MODEL_HUB_SENTENCE_T5_XL={encoder!r}",
                        "--gin",
                        "train.wandb_logging=False",
                    ],
                    {},
                )
        if not cache.exists():
            yield (
                GENREC,
                [sys.executable, "-m", "experiments.eval_popcontrast"],
                {
                    "PC_SPLIT": ds,
                    "PC_N_EVAL": "5000",
                    "PC_MARGINAL_M": "512",
                    "POPCONTRAST_RESULTS": str(ROOT / "results"),
                },
            )
        yield ROOT, [sys.executable, "-m", "experiments.benchmark.export_data", "--splits", ds], {}


def benchmark(runs, stage, work, models):
    for run in runs:
        # The classical training command also evaluates. The diagnostic TIGER was
        # already trained while preparing the original Amazon split.
        if stage in ("all", "train") and run != "legacy_beauty_full":
            yield ROOT, command(run, "train", work / "runs", models), {}
        if stage in ("all", "evaluate") and not run.startswith(("hstu_", "sasrec_")):
            cmd = command(run, "evaluate", work / "runs", models)
            if run == "legacy_beauty_full":
                cmd[cmd.index("--checkpoint") + 1] = str(checkpoint("beauty"))
            yield ROOT, cmd, {}


def diagnostics(search, work):
    for name in search:
        ds = name.lower()
        pilot = work / "isd_probe"
        confirm = work / "isd_confirmation"
        cmd = [
            sys.executable,
            "-m",
            "experiments.benchmark.isd_probe",
            "--dataset",
            ds,
            "--device",
            "cuda",
            "--beam",
            "20",
            "--batch-size",
            "4",
        ]
        yield ROOT, cmd + ["--n-valid", "1000", "--n-test", "3000", "--output", str(pilot)], {}
        yield (
            ROOT,
            cmd
            + [
                "--n-test",
                "7000",
                "--test-offset",
                "3000",
                "--selection-source",
                str(pilot / ds / "selection.json"),
                "--output",
                str(confirm),
            ],
            {},
        )


def summarize(runs, search, work, destination):
    from .collect import collect, read

    fixed = [name for name, run in FIXED.items() if run in runs]
    if fixed or search:
        collect(work, destination / "inputs", fixed, search)
        report(destination / "inputs", destination)
    if runs:
        rows = []
        for run in runs:
            folder = work / "runs" / run
            selected = read(folder / "validation_selection.json")["geometric"]["budget_5pct"]
            metrics = read(folder / "test_metrics.json")
            for rule, key in (("raw", "raw"), ("budget_5pct", selected)):
                rows.append(
                    dict(
                        run=run,
                        rule=rule,
                        method=key,
                        **{
                            m: metrics[key][m]
                            for m in (
                                "n_users",
                                "hits",
                                "R10",
                                "tailR10",
                                "headR10",
                                "N10",
                                "cov10",
                            )
                        },
                    )
                )
        write_csv(destination / "benchmark.csv", rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--suite",
        choices=["paper", "tiger", "lm", "isd", "all"],
        default="paper",
        help="paper = ten main settings and three ISD studies; all = 33 settings and ISD",
    )
    p.add_argument("--dataset", help="Limit to a split key such as beauty or ml1m")
    p.add_argument(
        "--stage", choices=["all", "prepare", "train", "evaluate", "summarize"], default="all"
    )
    p.add_argument("--device", default="0", help="CUDA_VISIBLE_DEVICES for child processes")
    p.add_argument("--output-root", type=Path, default=ROOT / "outputs/full")
    p.add_argument("--model-root", type=Path, default=ROOT / "models")
    p.add_argument(
        "--download-models", action="store_true", help="Fetch required LM backbones with hf"
    )
    p.add_argument(
        "--dry-run", action="store_true", help="Print the plan without writing or downloading"
    )
    args = p.parse_args()
    work, models = args.output_root.resolve(), args.model_root.resolve()
    if work.is_relative_to(ROOT / "results") or work.is_relative_to(ROOT / "reproduction"):
        p.error("Use a separate output root outside results/ and reproduction/")
    recipes = json.loads(RECIPES.read_text())
    runs, search = inventory(args.suite, args.dataset, recipes)
    if not (runs or search):
        p.error("No settings matched this suite and dataset")
    if args.stage == "train" and not runs:
        p.error("ISD uses the checkpoint from prepare. Use --stage evaluate.")
    datasets = {split(recipes[r]) for r in runs} | {s.lower() for s in search}
    bases = sorted(
        {Path(recipes[r]["training"]["base_model"]).name for r in runs if r.startswith("lcrec_")}
    )
    destination = work / "summary" / args.suite / (args.dataset or "combined")
    encoder = os.environ.get("PC_ENCODER", "sentence-transformers/sentence-t5-xl")
    if Path(encoder).exists():
        encoder = str(Path(encoder).resolve())
    print(f"{len(runs)} benchmark settings, {len(search)} ISD datasets. Output: {work}", flush=True)
    env = dict(
        os.environ, CUDA_VISIBLE_DEVICES=args.device, PC_ENCODER=encoder, WANDB_MODE="disabled"
    )
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT), str(GENREC), *filter(None, [env.get("PYTHONPATH")])]
    )
    if (
        args.stage != "summarize"
        and not args.dry_run
        and not (GENREC / "genrec/modules/t5.py").is_file()
    ):
        p.error("Missing genrec checkout. See reproduction/README.md for setup.")

    def launch(cwd, cmd, extra):
        print(
            f"[{cwd.name}] " + shlex.join([f"{k}={v}" for k, v in extra.items()] + cmd), flush=True
        )
        if not args.dry_run:
            subprocess.run(cmd, env={**env, **extra}, cwd=cwd, check=True)

    if args.stage != "summarize":
        for base in bases:
            target = models / base
            if args.download_models:
                launch(ROOT, ["hf", "download", BACKBONES[base], "--local-dir", str(target)], {})
            elif (
                args.stage != "prepare"
                and not (target / "config.json").is_file()
                and not args.dry_run
            ):
                p.error(
                    f"Missing {target}. Supply --download-models or point --model-root to the weights."
                )
        if args.stage in ("prepare", "all"):
            for job in preparation(datasets, encoder):
                launch(*job)
        if args.stage != "prepare":
            if not args.dry_run:
                for ds in datasets:
                    if not (DATA / f"{ds}.npz").is_file():
                        p.error(f"Missing {ds}. Run --stage prepare first.")
                for ds in {s.lower() for s in search} | (
                    {"beauty"} if "legacy_beauty_full" in runs else set()
                ):
                    if not checkpoint(ds).exists():
                        p.error(
                            f"Restore the TIGER checkpoint matching {ds}.json at {checkpoint(ds)}"
                        )
            for job in benchmark(runs, args.stage, work, models):
                launch(*job)
            if args.stage in ("all", "evaluate"):
                for job in diagnostics(search, work):
                    launch(*job)
    if args.stage in ("all", "evaluate", "summarize"):
        print(f"Summarize into {destination}", flush=True)
        if not args.dry_run:
            summarize(runs, search, work, destination)


if __name__ == "__main__":
    main()
