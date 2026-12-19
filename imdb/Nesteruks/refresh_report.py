"""Regenerate figures and publish the report from an existing full run."""
import json
import joblib
import pandas as pd
from train import ROOT, publish_report
from reports import generate_report

if __name__ == "__main__":
    out = ROOT / "artifacts/full"
    frame = pd.read_parquet(out / "predictions.parquet")
    read = lambda name: json.loads((out / name).read_text(encoding="utf-8"))
    generate_report(out, joblib.load(out / "model.joblib"), frame.text.to_numpy(),
        frame.actual.to_numpy(), frame.probability.to_numpy(), read("experiments.json"),
        read("metrics.json"), read("training_samples.json"))
    publish_report(out)
    print(ROOT / "report/report.html")
