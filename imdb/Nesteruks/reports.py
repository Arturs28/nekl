"""Publication-friendly figures plus a portable, escaped HTML report."""
import base64
import hashlib
import html
import json
import os
from pathlib import Path
import re

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".cache/matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay,
                             PrecisionRecallDisplay)
from sklearn.calibration import calibration_curve
from core import clean_text, explain, feature_weights

GREEN, RED, BLUE = "#168a67", "#db5b65", "#5368d4"


def highlighted(pipeline, text):
    # Unigrams only for a readable overlay; exact phrase contributions are listed separately.
    weights = dict(explain(pipeline, text, limit=100000))
    magnitude = max([abs(v) for k, v in weights.items() if " " not in k] or [1]) or 1
    parts = []
    for token in re.findall(r"\w+|[^\w]+", clean_text(text)):
        value = weights.get(token, 0)
        safe = html.escape(token)
        if value:
            rgb = "22,138,103" if value > 0 else "219,91,101"
            parts.append(f'<mark style="background:rgba({rgb},{0.12 + 0.55 * abs(value) / magnitude:.2f})">{safe}</mark>')
        else:
            parts.append(safe)
    return "".join(parts)


def error_hypothesis(text, contributions):
    lower = clean_text(text)
    clues = []
    if any(w in lower for w in ("although", "however", "but ", "despite")):
        clues.append("Mixed evaluation: a contrast may change which opinion is the author's final judgement.")
    if any(w in lower for w in ("horror", "kill", "murder", "dead", "blood")):
        clues.append("Plot vocabulary may describe disturbing events rather than dislike of the movie.")
    if any(w in lower for w in ("not ", "never ", "n't ")):
        clues.append("Negation may extend beyond the model's short n-gram window.")
    if not clues:
        clues.append("Local word associations may miss context, irony, comparisons, or the overall verdict.")
    strongest = ", ".join(repr(word) for word, _ in contributions[:4])
    return " ".join(clues) + f" Strongest local signals: {strongest}. These are hypotheses; inspect the full review to confirm."


def generate_report(out, pipeline, texts, labels, probabilities, results, summary, samples):
    out.mkdir(exist_ok=True, parents=True)
    dataset_name = summary.get("dataset", "Official IMDB")
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False,
                         "axes.spines.right": False, "figure.facecolor": "#fafbfE",
                         "axes.facecolor": "#fafbfE", "savefig.dpi": 160})
    plots = []

    def save(name, fig):
        fig.tight_layout()
        fig.savefig(out / f"{name}.png", bbox_inches="tight")
        fig.savefig(out / f"{name}.svg", bbox_inches="tight")
        plt.close(fig)
        plots.append(name)

    names = pipeline.named_steps["tfidf"].get_feature_names_out()
    weights = feature_weights(pipeline)
    negative = np.where(weights < 0)[0]
    positive = np.where(weights > 0)[0]
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    for ax, indices, color, title in zip(axes, [negative[np.argsort(weights[negative])[:15]],
            positive[np.argsort(weights[positive])[-15:]]], [RED, GREEN], ["Negative signals", "Positive signals"]):
        indices = indices[np.argsort(weights[indices])]
        ax.barh(names[indices], weights[indices], color=color)
        ax.set_title(title)
        ax.set_xlabel("Effective linear coefficient")
    save("feature_importance", fig)

    predictions = (probabilities >= 0.5).astype(int)
    correct = predictions == labels
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(labels, predictions, display_labels=["Negative", "Positive"], cmap="Blues", colorbar=False, ax=ax)
    ax.set_title(f"{dataset_name} test set · fixed threshold 0.5")
    save("confusion_matrix", fig)

    fig, ax = plt.subplots(figsize=(12, 5))
    x = np.arange(len(results))
    ax.bar(x - 0.18, [r["accuracy"] for r in results], 0.36, label="Accuracy", color=BLUE)
    ax.bar(x + 0.18, [r["f1"] for r in results], 0.36, label="F1", color=GREEN)
    ax.set_xticks(x, [r["name"].split(" · ")[1] for r in results], rotation=22, ha="right")
    ax.set_ylim(0, 1)
    ax.set_title("Experiments · training-only validation set")
    ax.legend()
    save("experiments", fig)

    fig, ax = plt.subplots(figsize=(9, 4))
    for mask, label, color in [(correct, "Correct", GREEN), (~correct, "Incorrect", RED)]:
        ax.hist(probabilities[mask], bins=np.linspace(0, 1, 26), alpha=0.65, label=label, color=color)
    ax.set(xlabel="P(positive)", ylabel="Reviews", title="Confidence is not a guarantee of correctness")
    ax.legend()
    save("confidence", fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    RocCurveDisplay.from_predictions(labels, probabilities, ax=axes[0])
    PrecisionRecallDisplay.from_predictions(labels, probabilities, ax=axes[1])
    axes[0].set_title("ROC curve")
    axes[1].set_title("Precision–recall curve")
    save("curves", fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    observed, predicted = calibration_curve(labels, probabilities, n_bins=10, strategy="quantile")
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Ideal calibration")
    ax.plot(predicted, observed, "o-", color=BLUE, label="Selected model")
    ax.set(xlabel="Mean predicted P(positive)", ylabel="Observed positive fraction", title="Reliability diagram · test set")
    ax.legend()
    save("calibration", fig)

    lengths = np.array([len(clean_text(t).split()) for t in texts])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    bins = [(0, 100), (100, 250), (250, 500), (500, int(lengths.max()) + 1)]
    for ax, metric, title in [(axes[0], correct, "Accuracy by review length"), (axes[1], labels, "Positive fraction by review length")]:
        values = [float(np.mean(metric[(lengths >= lo) & (lengths < hi)])) if np.any((lengths >= lo) & (lengths < hi)) else 0 for lo, hi in bins]
        bars = ax.bar([f"{lo}–{hi - 1}" for lo, hi in bins], values, color=BLUE)
        ax.set(title=title, xlabel="Words", ylim=(0, 1.12))
        for bar, (lo, hi) in zip(bars, bins):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, f"n={np.sum((lengths >= lo) & (lengths < hi))}", ha="center", fontsize=8)
    save("review_length", fig)

    confidence = np.maximum(probabilities, 1 - probabilities)
    failures = np.flatnonzero(~correct)
    worst = failures[np.argsort(-confidence[failures], kind="stable")[:3]]
    errors = []
    notes_path = Path(__file__).resolve().parent / "review_notes.json"
    reviewed_notes = json.loads(notes_path.read_text(encoding="utf-8")) if notes_path.exists() else {}
    for index in worst:
        contributions = explain(pipeline, texts[index])
        analysis = reviewed_notes.get(hashlib.sha256(texts[index].encode()).hexdigest(),
                                     error_hypothesis(texts[index], contributions))
        errors.append(dict(index=int(index), text=texts[index], actual=int(labels[index]),
            predicted=int(predictions[index]), confidence=float(confidence[index]),
            contributions=contributions, analysis=analysis))
    (out / "errors.json").write_text(json.dumps(errors, indent=2, ensure_ascii=False), encoding="utf-8")

    def esc(value):
        return html.escape(str(value))

    cards = "".join(f'<article><h3>Test review #{e["index"]} · {e["confidence"]:.1%} confidence</h3>'
        f'<p>True: {"positive" if e["actual"] else "negative"} · Predicted: {"positive" if e["predicted"] else "negative"}</p>'
        f'<p>{esc(e["analysis"])}</p><details><summary>Read full review and unigram highlights</summary>'
        f'<p class="review">{highlighted(pipeline, e["text"])}</p></details>'
        f'<p>Exact phrase contributions: {esc(e["contributions"][:10])}</p></article>' for e in errors)
    figures = "".join(f'<figure><img alt="{esc(name.replace("_", " "))}" src="data:image/png;base64,'
        + base64.b64encode((out / f"{name}.png").read_bytes()).decode() + '"></figure>' for name in plots)
    rows = "".join(f'<tr><td>{esc(r["name"])}</td><td>{r["accuracy"]:.2%}</td><td>{r["f1"]:.4f}</td><td>{r["seconds"]:.1f}s</td></tr>' for r in results)
    sample_html = "".join(f'<details><summary>Training example · label {s["label"]}</summary><p>{esc(s["raw"])}</p><p><b>Cleaned:</b> {esc(s["cleaned"])}</p></details>' for s in samples)
    page = f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Nesteruks · IMDB sentiment lab</title><style>
*{{box-sizing:border-box}}body{{margin:0;background:#f4f5f9;color:#20283d;font:16px/1.65 system-ui,sans-serif}}main{{max-width:1120px;margin:auto;padding:52px 24px}}header{{border-bottom:1px solid #d5daea;padding-bottom:24px}}h1{{font-size:clamp(36px,6vw,66px);letter-spacing:-.05em;line-height:1.05}}.eyebrow{{letter-spacing:.18em;color:#5368d4;font-size:12px;font-weight:800}}article,figure,section{{background:white;border:1px solid #e0e4ef;border-radius:16px;padding:24px;margin:20px 0}}img{{width:100%;height:auto}}.stats{{display:flex;gap:18px;flex-wrap:wrap}}.stats article{{flex:1;min-width:170px}}strong{{font-size:28px;color:#5368d4}}table{{width:100%;border-collapse:collapse}}td,th{{text-align:left;padding:12px;border-bottom:1px solid #e0e4ef}}.review{{white-space:pre-wrap}}mark{{color:inherit;border-radius:3px}}summary{{cursor:pointer;font-weight:600}}details{{margin:16px 0}}footer{{color:#647089}}@media print{{details{{display:block}}main{{padding:0}}article,figure{{break-inside:avoid}}}}</style>
<main><header><p class="eyebrow">NESTERUKS / MACHINE LEARNING LAB</p><h1>Reading between<br>the reviews.</h1><p>An explainable sentiment classifier, measured on a held-out test set. Dataset: {esc(dataset_name)}.</p></header>
<div class="stats"><article>Test accuracy<br><strong>{summary["test"]["accuracy"]:.2%}</strong></article><article>Test F1<br><strong>{summary["test"]["f1"]:.4f}</strong></article><article>Test reviews<br><strong>{summary["test_size"]:,}</strong></article></div>
<section><h2>Protocol & result</h2><p>Winner: <b>{esc(summary["selected"]["name"])}</b>. Seven fixed experiments use the same stratified 80/20 split of the training data. Selection uses validation F1 only; the winner is refit on all training data before test evaluation. The baseline also receives a separately reported test evaluation. Test results never choose parameters. Custom uploads reserve 20% for testing before the training/validation split.</p>
<p>Baseline test accuracy: {summary["baseline_test"]["accuracy"]:.2%}; F1: {summary["baseline_test"]["f1"]:.4f}. Winner test ROC AUC: {summary["test"]["roc_auc"]:.4f}; Brier score: {summary["test"]["brier"]:.4f}. Confidence values are uncalibrated model estimates, not guarantees.</p>
<table><thead><tr><th>Experiment</th><th>Validation accuracy</th><th>Validation F1</th><th>Fit + score</th></tr></thead><tbody>{rows}</tbody></table></section>
{figures}<section><h2>Three most confident mistakes</h2><p>Ranked by predicted-class probability. Explanations below are evidence-based hypotheses, not verified causes. Highlights show unigram contributions only; phrases also influence the model.</p></section>{cards}
<section><h2>Five reproducible training examples</h2>{sample_html}</section>
<section><h2>How it works</h2><p>HTML tags are removed, entities decoded, whitespace collapsed and text lowercased. Negation stays intact. TF-IDF turns words and phrases into sparse vectors. Logistic regression learns signed weights; NB-weighted logistic regression rescales features using training-class log-count ratios. Each contribution equals TF-IDF × effective weight. The sum plus the intercept determines the log odds.</p><p>Bigrams can capture “not good”; a larger vocabulary can preserve useful rare phrases. Built-in English stopwords remove negations, which can harm sentiment analysis. These are motivations, not promised improvements: compare the measured results above. Short n-grams still struggle with sarcasm, long-distance negation, mixed opinions and domain shifts.</p></section>
<footer>Dataset: {esc(dataset_name)}. Official IMDB data comes from Stanford Large Movie Review Dataset via Hugging Face stanfordnlp/imdb; custom runs use user-uploaded data. Seed 42. Generated {esc(summary["created"])}. Charts are also exported as PNG and SVG.</footer></main></html>'''
    (out / "report.html").write_text(page, encoding="utf-8")
