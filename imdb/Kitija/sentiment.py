"""IMDB sentimenta klasifikators.

Pilns palaišana: python sentiment.py
Interaktīvā pārbaude: python sentiment.py --interactive
"""

from __future__ import annotations

import argparse
import html
import random
import re
import sys
from pathlib import Path

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    PrecisionRecallDisplay,
    RocCurveDisplay,
    roc_curve,
    auc,
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix, f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from wordcloud import WordCloud

HERE = Path(__file__).resolve().parent
IMDB_DIR = HERE.parent
REPORT_DIR = HERE / "report"
MODEL_FILE = HERE / "model.joblib"
sys.path.insert(0, str(IMDB_DIR))
from load_data import get_imdb_data  # noqa: E402

matplotlib.use("Agg")
RANDOM_STATE = 42


def clean_text(text: str) -> str:
    text = html.unescape(str(text))
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.lower().strip()


def make_model(ngram_range=(1, 1), max_features=None, min_df=1, stop_words=None,
               classifier="lr", C=1.0):
    vectorizer = TfidfVectorizer(
        ngram_range=ngram_range,
        max_features=max_features,
        min_df=min_df,
        stop_words=stop_words,
        sublinear_tf=True,
    )
    if classifier == "nb":
        clf = MultinomialNB(alpha=0.1)
    else:
        params = {"alpha": 1.0 / C} if "alpha" in LogisticRegression().get_params() else {"C": C}
        clf = LogisticRegression(max_iter=2000, **params)
    return Pipeline([("tfidf", vectorizer), ("clf", clf)])


def evaluate(name, model, train_text, train_labels, test_text, test_labels):
    model.fit(train_text, train_labels)
    predicted = model.predict(test_text)
    return {
        "name": name,
        "accuracy": accuracy_score(test_labels, predicted),
        "f1": f1_score(test_labels, predicted),
        "model": model,
        "predicted": predicted,
    }


def show_samples(texts, labels, count=4):
    print("\nParaugi pirms un pēc attīrīšanas:")
    random.seed(RANDOM_STATE)
    for i in random.sample(range(len(texts)), count):
        print(f"Klase={labels[i]} | PIRMS: {texts[i][:180].replace(chr(10), ' ')}")
        print(f"          PĒC:   {clean_text(texts[i])[:180]}")


def plot_experiments(results):
    names = [r["name"] for r in results]
    x = np.arange(len(results))
    fig, ax = plt.subplots(figsize=(12, 5))
    width = 0.38
    bars1 = ax.bar(x - width / 2, [r["accuracy"] for r in results], width, label="Accuracy")
    bars2 = ax.bar(x + width / 2, [r["f1"] for r in results], width, label="F1")
    ax.bar_label(bars1, fmt="%.3f", padding=2, fontsize=8)
    ax.bar_label(bars2, fmt="%.3f", padding=2, fontsize=8)
    ax.set_xticks(x, names)
    ax.set_ylim(0.75, 1)
    ax.set_ylabel("Rezultāts testa kopā")
    ax.set_title("Eksperimentu salīdzinājums")
    ax.legend()
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "experiments.png", dpi=130)
    plt.close(fig)


def plot_top_words(model):
    vectorizer = model.named_steps["tfidf"]
    classifier = model.named_steps["clf"]
    names = vectorizer.get_feature_names_out()
    coefficients = classifier.coef_[0]
    negative = np.argsort(coefficients)[:15]
    positive = np.argsort(coefficients)[-15:]
    indices = np.concatenate([negative, positive])
    colors = ["#d64545"] * 15 + ["#2d9b57"] * 15
    fig, ax = plt.subplots(figsize=(9, 9))
    ax.barh(range(30), coefficients[indices], color=colors)
    ax.set_yticks(range(30), names[indices])
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title("15 negatīvie un 15 pozitīvie svarīgākie vārdi/frāzes")
    ax.set_xlabel("Loģistiskās regresijas koeficients")
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "top_words.png", dpi=130)
    plt.close(fig)


def plot_confusion(labels, predicted):
    fig, ax = plt.subplots(figsize=(5, 5))
    ConfusionMatrixDisplay(confusion_matrix(labels, predicted),
                           display_labels=["Negatīva (0)", "Pozitīva (1)"]).plot(
        ax=ax, cmap="Blues", values_format="d", colorbar=False)
    ax.set_title("Kļūdu matrica")
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "confusion_matrix.png", dpi=130)
    plt.close(fig)


def analyze_errors(model, test_text, test_raw, test_labels, count=3):
    probabilities = model.predict_proba(test_text)[:, 1]
    predicted = (probabilities >= 0.5).astype(int)
    confidence = np.maximum(probabilities, 1 - probabilities)
    wrong = np.where(predicted != np.asarray(test_labels))[0]
    worst = wrong[np.argsort(-confidence[wrong])[:count]]
    lines = ["# Trīs kļūdas ar vislielāko pārliecību", ""]
    print("\nTrīs kļūdas ar vislielāko pārliecību:")
    for rank, index in enumerate(worst, 1):
        actual = int(test_labels[index])
        guess = int(predicted[index])
        print(f"{rank}. ieraksts #{index}: patiesā={actual}, prognoze={guess}, "
              f"pārliecība={confidence[index]:.1%}")
        print(test_raw[index][:500].replace("\n", " "))
        lines.append(f"{rank}. Ieraksts #{index}: patiesā {actual}, prognoze {guess}, "
                     f"pārliecība {confidence[index]:.1%}.")
        lines.append("")
        lines.append(test_raw[index][:1000].replace("\n", " "))
        lines.append("")
    (REPORT_DIR / "errors.md").write_text("\n".join(lines), encoding="utf-8")


def plot_confidence(model, test_text, test_labels):
    probabilities = model.predict_proba(test_text)[:, 1]
    predicted = (probabilities >= 0.5).astype(int)
    correct = predicted == np.asarray(test_labels)
    fig, ax = plt.subplots(figsize=(8, 5))
    bins = np.linspace(0, 1, 31)
    ax.hist(probabilities[correct], bins=bins, alpha=0.75, label="Pareizas", color="#2d9b57")
    ax.hist(probabilities[~correct], bins=bins, alpha=0.75, label="Kļūdainas", color="#d64545")
    ax.set_xlabel("Prognozētā pozitīvās klases varbūtība")
    ax.set_ylabel("Atsauksmju skaits")
    ax.set_title("Modeļa pārliecības sadalījums")
    ax.legend()
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "confidence_histogram.png", dpi=130)
    plt.close(fig)


def plot_roc_pr(model, test_text, test_labels):
    probabilities = model.predict_proba(test_text)[:, 1]
    fig, (roc_ax, pr_ax) = plt.subplots(1, 2, figsize=(12, 5))
    RocCurveDisplay.from_predictions(test_labels, probabilities, ax=roc_ax)
    roc_ax.plot([0, 1], [0, 1], "k--", linewidth=0.8)
    PrecisionRecallDisplay.from_predictions(test_labels, probabilities, ax=pr_ax)
    roc_ax.set_title("ROC līkne")
    pr_ax.set_title("Precision-Recall līkne")
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "roc_pr.png", dpi=130)
    plt.close(fig)


def plot_wordclouds(train_raw, train_labels):
    labels = np.asarray(train_labels)
    positive_text = " ".join(train_raw[i] for i in np.where(labels == 1)[0])
    negative_text = " ".join(train_raw[i] for i in np.where(labels == 0)[0])
    stopwords = {"br", "the", "a", "an", "and", "of", "to", "is", "in", "it",
                 "that", "this", "with", "for", "on", "as", "was", "be"}
    for name, text, color in (
        ("positive_wordcloud", positive_text, "#2d9b57"),
        ("negative_wordcloud", negative_text, "#d64545"),
    ):
        cloud = WordCloud(width=900, height=500, background_color="white",
                          stopwords=stopwords, collocations=False,
                          color_func=lambda *args, **kwargs: color).generate(text)
        cloud.to_file(str(REPORT_DIR / f"{name}.png"))


def plot_length_effect(model, test_raw, test_text, test_labels):
    lengths = np.array([len(text.split()) for text in test_raw])
    predicted = model.predict(test_text)
    labels = np.asarray(test_labels)
    bins = [(0, 100), (100, 150), (150, 250), (250, 500), (500, 10**9)]
    names = ["<100", "100-149", "150-249", "250-499", "500+"]
    accuracies, positive_shares, counts = [], [], []
    for low, high in bins:
        mask = (lengths >= low) & (lengths < high)
        counts.append(int(mask.sum()))
        accuracies.append(accuracy_score(labels[mask], predicted[mask]) if mask.any() else 0)
        positive_shares.append(float(labels[mask].mean()) if mask.any() else 0)

    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(names))
    ax.bar(x, accuracies, color="#4c78a8", label="Precizitāte")
    ax.plot(x, positive_shares, "o-", color="#f58518", label="Pozitīvo īpatsvars")
    ax.set_xticks(x, [f"{name}\n(n={count})" for name, count in zip(names, counts)])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Vērtība")
    ax.set_title("Atsauksmes garuma ietekme")
    ax.legend()
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "length_effect.png", dpi=130)
    plt.close(fig)


def write_text_xray(model, test_raw, test_labels, count=4):
    coefficients = model.named_steps["clf"].coef_[0]
    vocabulary = model.named_steps["tfidf"].vocabulary_
    names = model.named_steps["tfidf"].get_feature_names_out()
    rng = np.random.default_rng(RANDOM_STATE)
    indices = rng.choice(len(test_raw), size=min(count, len(test_raw)), replace=False)
    scale = float(np.percentile(np.abs(coefficients), 95))

    blocks = []
    for index in indices:
        raw = test_raw[index]
        spans = []
        last = 0
        for match in re.finditer(r"\w+", raw):
            spans.append(html.escape(raw[last:match.start()]))
            word = match.group(0)
            weight = 0.0
            key = word.lower()
            if key in vocabulary:
                weight = float(coefficients[vocabulary[key]])
            intensity = min(abs(weight) / scale if scale else 0.0, 1.0)
            if weight > 0:
                background = f"rgba(45,155,87,{0.12 + 0.68 * intensity:.2f})"
            elif weight < 0:
                background = f"rgba(214,69,69,{0.12 + 0.68 * intensity:.2f})"
            else:
                background = "transparent"
            spans.append(
                f'<span title="{weight:+.3f}" style="background:{background}">'
                f'{html.escape(word)}</span>'
            )
            last = match.end()
        spans.append(html.escape(raw[last:]))
        actual = int(test_labels[index])
        probability = model.predict_proba([clean_text(test_raw[index])])[0, 1]
        predicted = int(probability >= 0.5)
        blocks.append(
            '<article><h3>' + f'Atsauksme #{index}' +
            '</h3><p class="text">' + "".join(spans) + '</p>' +
            f'<p>Patiesā klase: {actual}; prognoze: {predicted}; '
            f'pozitīvās klases varbūtība: {probability:.1%}</p></article>'
        )

    page = """<!doctype html>
<html lang="lv"><head><meta charset="utf-8"><title>Teksta rentgens</title>
<style>body{font-family:Arial,sans-serif;max-width:950px;margin:auto;padding:24px;background:#f4f6f8}
article{background:white;padding:16px;margin:16px 0;border-radius:8px}
.text{line-height:1.9} span{border-radius:3px;padding:1px}</style></head>
<body><h1>Teksta rentgens</h1>
<p>Zaļš = pozitīva ietekme, sarkans = negatīva ietekme. Tumšāka krāsa nozīmē lielāku svaru.
Peles novietošana virs vārda parāda tā modeļa svaru.</p>
""" + "".join(blocks) + "</body></html>"
    (REPORT_DIR / "text_xray.html").write_text(page, encoding="utf-8")


def interactive(model):
    print("Ievadi atsauksmi (tukša rinda — iziet):")
    while True:
        try:
            text = input("Atsauksme> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text:
            break
        prediction = int(model.predict([clean_text(text)])[0])
        confidence = model.predict_proba([clean_text(text)])[0, prediction]
        print(f"Prognoze: {'Pozitīva (1)' if prediction else 'Negatīva (0)'} "
              f"| pārliecība: {confidence:.1%}")


def analyze_text(model, text: str):
    cleaned = clean_text(text)
    if not cleaned:
        print("Ievades teksts ir tukšs.")
        return
    prediction = int(model.predict([cleaned])[0])
    probabilities = model.predict_proba([cleaned])[0]
    print(f"Teksts: {text}")
    prediction_name = "Pozitiva (1)" if prediction else "Negativa (0)"
    print(f"Prognoze: {prediction_name}")
    print(f"Pārliecība: {probabilities[prediction]:.1%}")
    print(f"Negatīvās klases iespējamība: {probabilities[0]:.1%}")
    print(f"Pozitīvās klases iespējamība: {probabilities[1]:.1%}")


def write_results(results):
    rows = ["| Eksperiments | Accuracy | F1 |", "|---|---|---|"]
    for result in results:
        rows.append(f"| {result['name']} | {result['accuracy']:.4f} | {result['f1']:.4f} |")
    (REPORT_DIR / "results.md").write_text("\n".join(rows) + "\n", encoding="utf-8")


def write_html_report(results):
    result_rows = "".join(
        "<tr>"
        f"<td>{html.escape(result['name'])}</td>"
        f"<td>{result['accuracy']:.4f}</td>"
        f"<td>{result['f1']:.4f}</td>"
        "</tr>"
        for result in results
    )
    errors = (REPORT_DIR / "errors.md").read_text(encoding="utf-8")
    errors_html = html.escape(errors).replace("\n", "<br>")
    final = results[-1]

    page = f"""<!doctype html>
<html lang="lv">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>IMDB sentimenta klasifikatora atskaite</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 0; background: #f4f6f8; color: #20242a; }}
    main {{ max-width: 1100px; margin: 0 auto; padding: 24px; }}
    h1, h2 {{ color: #183b65; }}
    .summary {{ display: flex; gap: 16px; flex-wrap: wrap; }}
    .card {{ background: white; border-radius: 8px; padding: 18px; box-shadow: 0 2px 8px #0002;
             flex: 1; min-width: 220px; }}
    .metric {{ font-size: 2rem; font-weight: bold; color: #2676bd; }}
    section {{ background: white; border-radius: 8px; padding: 20px; margin: 20px 0;
               box-shadow: 0 2px 8px #0002; }}
    table {{ width: 100%; border-collapse: collapse; }}
    th, td {{ border: 1px solid #ccd3da; padding: 8px; text-align: left; }}
    th {{ background: #eaf1f8; }}
    img {{ max-width: 100%; height: auto; display: block; margin: 12px auto; }}
    .errors {{ line-height: 1.55; }}
  </style>
</head>
<body>
<main>
  <h1>IMDB sentimenta klasifikatora atskaite</h1>
  <p>Atsauksmes klasificē kā pozitīvas (1) vai negatīvas (0).</p>
  <div class="summary">
    <div class="card">Gala modelis<strong>{html.escape(final['name'])}</strong></div>
    <div class="card">Accuracy<div class="metric">{final['accuracy']:.2%}</div></div>
    <div class="card">F1-score<div class="metric">{final['f1']:.2%}</div></div>
  </div>

  <section>
    <h2>Eksperimentu salīdzinājums</h2>
    <img src="experiments.png" alt="Eksperimentu Accuracy un F1 salīdzinājums">
    <table>
      <thead><tr><th>Eksperiments</th><th>Accuracy</th><th>F1</th></tr></thead>
      <tbody>{result_rows}</tbody>
    </table>
  </section>

  <section>
    <h2>Vissvarīgākie pozitīvie un negatīvie vārdi/frāzes</h2>
    <img src="top_words.png" alt="Top pozitīvie un negatīvie vārdi">
  </section>

  <section>
    <h2>Kļūdu matrica</h2>
    <img src="confusion_matrix.png" alt="Kļūdu matrica">
  </section>

  <section>
    <h2>Kļūdu ar vislielāko pārliecību analīze</h2>
    <div class="errors">{errors_html}</div>
  </section>

  <section>
    <h2>Modeļa pārliecības sadalījums</h2>
    <img src="confidence_histogram.png" alt="Modeļa pārliecības histogramma">
  </section>

  <section>
    <h2>ROC un Precision-Recall līknes</h2>
    <img src="roc_pr.png" alt="ROC un Precision-Recall līknes">
  </section>

  <section>
    <h2>Vārdu mākoņi</h2>
    <img src="positive_wordcloud.png" alt="Pozitīvo atsauksmju vārdu mākonis">
    <img src="negative_wordcloud.png" alt="Negatīvo atsauksmju vārdu mākonis">
  </section>

  <section>
    <h2>Atsauksmes garuma ietekme</h2>
    <img src="length_effect.png" alt="Atsauksmes garuma ietekmes grafiks">
  </section>

  <section>
    <h2>Teksta rentgens</h2>
    <p><a href="text_xray.html">Atvērt teksta rentgena HTML failu</a></p>
  </section>
</main>
</body>
</html>
"""
    (REPORT_DIR / "report.html").write_text(page, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--interactive", action="store_true",
                        help="interaktīva teksta ievade")
    parser.add_argument("--text", help="viena atsauksme, ko analizēt")
    parser.add_argument("--file", help="teksta fails ar vienu vai vairākām rindām")
    args = parser.parse_args()

    if args.interactive or args.text is not None or args.file is not None:
        if not MODEL_FILE.exists():
            print("Modeļa fails nav atrasts. Vispirms palaid programmu bez --interactive.")
            return
        model = joblib.load(MODEL_FILE)
        if args.text is not None:
            analyze_text(model, args.text)
        elif args.file is not None:
            path = Path(args.file)
            if not path.exists():
                print(f"Fails nav atrasts: {path}")
                return
            reviews = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()
                       if line.strip()]
            if not reviews:
                print("Fails nesatur atsauksmes.")
                return
            for number, review in enumerate(reviews, 1):
                print(f"\n=== Atsauksme {number} ===")
                analyze_text(model, review)
        else:
            interactive(model)
        return

    train_raw, train_labels, test_raw, test_labels = get_imdb_data()
    train_text = [clean_text(text) for text in train_raw]
    test_text = [clean_text(text) for text in test_raw]
    show_samples(train_raw, train_labels)

    experiments = [
        ("Baseline 1-g, 5k", make_model(ngram_range=(1, 1), max_features=5000)),
        ("Bigrammas 1-2, 5k", make_model(ngram_range=(1, 2), max_features=5000)),
        ("Vārdnīca 20k", make_model(ngram_range=(1, 2), max_features=20000)),
        ("Bez stop-vārdiem", make_model(ngram_range=(1, 2), min_df=2)),
        ("Stopwords english", make_model(ngram_range=(1, 2), min_df=2,
                                          stop_words="english")),
        ("Naive Bayes", make_model(ngram_range=(1, 2), min_df=2, classifier="nb")),
    ]
    results = []
    for name, model in experiments:
        print(f"Trenē: {name}")
        results.append(evaluate(name, model, train_text, train_labels, test_text, test_labels))
        print(f"  accuracy={results[-1]['accuracy']:.4f} F1={results[-1]['f1']:.4f}")

    final = evaluate("Tuned LR C=4", make_model(ngram_range=(1, 2), min_df=2, C=4),
                     train_text, train_labels, test_text, test_labels)
    results.append(final)
    print(f"Tuned LR: accuracy={final['accuracy']:.4f} F1={final['f1']:.4f}")

    REPORT_DIR.mkdir(exist_ok=True)
    write_results(results)
    plot_experiments(results)
    plot_top_words(final["model"])
    plot_confusion(test_labels, final["predicted"])
    analyze_errors(final["model"], test_text, test_raw, test_labels)
    plot_confidence(final["model"], test_text, test_labels)
    plot_roc_pr(final["model"], test_text, test_labels)
    plot_wordclouds(train_raw, train_labels)
    plot_length_effect(final["model"], test_raw, test_text, test_labels)
    write_text_xray(final["model"], test_raw, test_labels)
    write_html_report(results)
    joblib.dump(final["model"], MODEL_FILE)

    print("\nInteraktīvās pārbaudes piemēri:")
    interactive(final["model"])
    print(f"\nGala rezultāts: accuracy={final['accuracy']:.4f}, F1={final['f1']:.4f}")
    print(f"Grafiki un atskaite: {REPORT_DIR}")


if __name__ == "__main__":
    main()
