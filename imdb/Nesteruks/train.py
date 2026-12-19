"""Run the fixed seven-experiment protocol and generate all assignment outputs."""
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import argparse
from datetime import datetime, timezone
import hashlib
import json
import platform
import shutil
import time
import joblib
import numpy as np
import sklearn
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, brier_score_loss
from sklearn.model_selection import train_test_split
from core import EXPERIMENTS, build_pipeline, clean_text
from data import load_data
from reports import generate_report


def metrics(y, probability):
    prediction = probability >= 0.5
    return dict(accuracy=float(accuracy_score(y, prediction)), f1=float(f1_score(y, prediction)),
                roc_auc=float(roc_auc_score(y, probability)), brier=float(brier_score_loss(y, probability)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Use stratified 3000/1500 subsets; smoke check, not a final benchmark")
    parser.add_argument("--dataset", type=Path, help="Labeled custom CSV; evaluated separately from the IMDB benchmark")
    parser.add_argument("--run-id", help="Unique desktop run name; outputs stay under artifacts/runs")
    args = parser.parse_args()
    if args.dataset:
        from desktop_data import custom_splits
        train, test = custom_splits(args.dataset)
    else:
        train, test = load_data()
    if args.quick and args.dataset:
        parser.error("--quick uses official IMDB data only")
    if args.quick:
        train = train.groupby("label", group_keys=False).sample(n=1500, random_state=42).reset_index(drop=True)
        test = test.groupby("label", group_keys=False).sample(n=750, random_state=42).reset_index(drop=True)
    out = ROOT / "artifacts" / ("quick" if args.quick else "full")
    if args.run_id:
        if not args.run_id or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for c in args.run_id):
            parser.error("--run-id must contain letters, numbers, - or _ only")
        out = ROOT / "artifacts/runs" / args.run_id
    elif args.dataset:
        out = ROOT / "artifacts/runs" / datetime.now().strftime("custom-%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True, exist_ok=True)
    texts, labels = train.text.to_numpy(), train.label.to_numpy()
    test_texts, test_labels = test.text.to_numpy(), test.label.to_numpy()
    fit_ids, val_ids = train_test_split(np.arange(len(train)), test_size=0.2, stratify=labels, random_state=42)
    rng = np.random.default_rng(42)
    samples = [dict(index=int(i), label=int(labels[i]), raw=texts[i], cleaned=clean_text(texts[i]))
               for i in rng.choice(len(train), 5, replace=False)]
    (out / "training_samples.json").write_text(json.dumps(samples, indent=2), encoding="utf-8")
    results = []
    for spec in EXPERIMENTS:
        print(f'Running {spec["name"]}…', flush=True)
        start = time.perf_counter()
        pipeline = build_pipeline(spec)
        pipeline.fit(texts[fit_ids], labels[fit_ids])
        score = metrics(labels[val_ids], pipeline.predict_proba(texts[val_ids])[:, 1])
        results.append(dict(**spec, **score, seconds=round(time.perf_counter() - start, 2),
                            vocabulary=len(pipeline.named_steps["tfidf"].vocabulary_)))
        print(f'  validation accuracy={score["accuracy"]:.4f}, F1={score["f1"]:.4f}', flush=True)
    winner = max(results, key=lambda row: row["f1"])
    print(f'Selected by validation F1: {winner["name"]}. Refitting on all training reviews…', flush=True)
    pipeline = build_pipeline(winner).fit(texts, labels)
    probability = pipeline.predict_proba(test_texts)[:, 1]
    baseline = pipeline if winner["name"] == EXPERIMENTS[0]["name"] else build_pipeline(EXPERIMENTS[0]).fit(texts, labels)
    summary = dict(created=datetime.now(timezone.utc).isoformat(), seed=42, quick=args.quick,
        train_size=len(train), fit_size=len(fit_ids), validation_size=len(val_ids), test_size=len(test),
        dataset="My uploaded reviews" if args.dataset else "Official IMDB",
        selected=winner, test=metrics(test_labels, probability),
        baseline_test=metrics(test_labels, baseline.predict_proba(test_texts)[:, 1]),
        python=platform.python_version(), sklearn=sklearn.__version__,
        data_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
                     ([args.dataset] if args.dataset else (ROOT / "data").glob("*.parquet"))})
    joblib.dump(pipeline, out / "model.joblib", compress=3)
    (out / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "experiments.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    import pandas as pd
    pd.DataFrame(results).to_csv(out / "experiments.csv", index=False)
    pd.DataFrame(dict(text=test_texts, actual=test_labels, probability=probability,
                      predicted=(probability >= 0.5).astype(int))).to_parquet(out / "predictions.parquet", index=False)
    generate_report(out, pipeline, test_texts, test_labels, probability, results, summary, samples)
    if not args.quick and not args.dataset and not args.run_id:
        publish_report(out)
    print(json.dumps(summary["test"], indent=2), flush=True)
    print(f'Report: {out / "report.html"}', flush=True)


def publish_report(out):
    """Keep the graphical submission in Git; keep model and dataset local."""
    target = ROOT / "report"
    target.mkdir(exist_ok=True)
    for path in out.iterdir():
        if path.suffix in {".png", ".svg", ".html", ".json"}:
            shutil.copy2(path, target / path.name)


if __name__ == "__main__":
    main()
