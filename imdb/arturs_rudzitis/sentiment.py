"""IMDB atsauksmju sentimenta klasifikators un grafiskā atskaite."""
from __future__ import annotations

import argparse
import base64
import html
import json
import random
import re
import sys
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
import webbrowser

import joblib
import matplotlib
import numpy as np

HERE = Path(__file__).resolve().parent
IMDB_DIR = HERE.parent
REPORT_DIR = HERE / "report"
MODEL_PATH = HERE / "sentiment_model.joblib"
RANDOM_STATE = 42
LABELS = ("Negatīva (0)", "Pozitīva (1)")
EXAMPLE_REVIEW = "I loved this film. The acting was brilliant, and the story was moving."

if str(IMDB_DIR) not in sys.path:
    sys.path.insert(0, str(IMDB_DIR))

from load_data import get_imdb_data  # noqa: E402

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
)
from sklearn.naive_bayes import MultinomialNB  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402

TAG_RE = re.compile(r"<[^>]+>")
SPACE_RE = re.compile(r"\s+")
NEGATIONS = {
    "not", "no", "nor", "never", "nothing", "none", "nobody", "neither",
    "nowhere", "cannot", "without", "against", "but", "however", "although",
}
SAFE_STOP_WORDS = sorted(ENGLISH_STOP_WORDS - NEGATIONS)


def clean_text(text: str) -> str:
    """Noņem HTML tagus, atkodē HTML simbolus un normalizē tekstu."""
    text = html.unescape(str(text))
    text = TAG_RE.sub(" ", text)
    return SPACE_RE.sub(" ", text).strip().lower()


@dataclass(frozen=True)
class Experiment:
    name: str
    vectorizer: dict[str, Any]
    classifier: Any


@dataclass(frozen=True)
class Result:
    name: str
    accuracy: float
    f1: float
    features: int
    seconds: float


def make_model(experiment: Experiment) -> Pipeline:
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(**experiment.vectorizer)),
            ("classifier", experiment.classifier),
        ]
    )


def logistic_regression(c: float = 1.0) -> LogisticRegression:
    """Saglabā C regularizācijas nozīmi arī sklearn versijās ar alpha parametru."""
    parameters: dict[str, Any] = {
        "max_iter": 1000,
        "random_state": RANDOM_STATE,
    }
    if "alpha" in LogisticRegression().get_params():
        parameters["alpha"] = 1.0 / c
    else:
        parameters["C"] = c
    return LogisticRegression(**parameters)


def experiments() -> list[Experiment]:
    return [
        Experiment(
            "Baseline: unigrammas, 5k",
            {"ngram_range": (1, 1), "max_features": 5000},
            logistic_regression(),
        ),
        Experiment(
            "Bigrammas, 5k",
            {"ngram_range": (1, 2), "max_features": 5000},
            logistic_regression(),
        ),
        Experiment(
            "Bigrammas, 20k",
            {"ngram_range": (1, 2), "max_features": 20000},
            logistic_regression(),
        ),
        Experiment(
            "Angļu stop-vārdi (noliegumi saglabāti)",
            {
                "ngram_range": (1, 2),
                "max_features": 20000,
                "stop_words": SAFE_STOP_WORDS,
            },
            logistic_regression(),
        ),
        Experiment(
            "Multinomial Naive Bayes, 20k",
            {"ngram_range": (1, 2), "max_features": 20000},
            MultinomialNB(alpha=0.1),
        ),
        Experiment(
            "Gala modelis: bigrammas, sublinear TF",
            {
                "ngram_range": (1, 2),
                "min_df": 2,
                "max_df": 0.9,
                "max_features": 50000,
                "sublinear_tf": True,
            },
            logistic_regression(c=4.0),
        ),
    ]


def show_training_samples(texts: list[str], labels: list[int]) -> None:
    print("\n=== Nejauši treniņa piemēri (pirms un pēc tīrīšanas) ===")
    rng = random.Random(RANDOM_STATE)
    for index in rng.sample(range(len(texts)), min(4, len(texts))):
        print(f"\nKlase: {LABELS[int(labels[index])]}")
        print("Pirms:", texts[index][:250].replace("\n", " "), "...")
        print("Pēc:  ", clean_text(texts[index])[:250], "...")


def evaluate_experiments(
    x_train: list[str],
    y_train: list[int],
    x_test: list[str],
    y_test: list[int],
) -> tuple[list[Result], Pipeline]:
    results = []
    final_model = None
    for experiment in experiments():
        model = make_model(experiment)
        started = time.perf_counter()
        model.fit(x_train, y_train)
        prediction = model.predict(x_test)
        elapsed = time.perf_counter() - started
        vectorizer = model.named_steps["tfidf"]
        result = Result(
            experiment.name,
            accuracy_score(y_test, prediction),
            f1_score(y_test, prediction),
            len(vectorizer.vocabulary_),
            elapsed,
        )
        results.append(result)
        print(
            f"{result.name:<43} accuracy={result.accuracy:.4f} "
            f"F1={result.f1:.4f} pazīmes={result.features:,} "
            f"laiks={result.seconds:.1f}s"
        )
        final_model = model
    if final_model is None:
        raise RuntimeError("Eksperimentu sarakstā nav neviena modeļa.")
    return results, final_model


def top_terms(model: Pipeline, text: str, count: int = 5) -> tuple[list[str], list[str]]:
    vectorizer = model.named_steps["tfidf"]
    classifier = model.named_steps["classifier"]
    values = vectorizer.transform([text]).multiply(classifier.coef_[0]).toarray()[0]
    names = vectorizer.get_feature_names_out()
    positive = np.argsort(values)[-count:][::-1]
    negative = np.argsort(values)[:count]
    return (
        [f"{names[i]} ({values[i]:+.3f})" for i in positive if values[i] > 0],
        [f"{names[i]} ({values[i]:+.3f})" for i in negative if values[i] < 0],
    )


def write_error_analysis(
    model: Pipeline,
    raw_test: list[str],
    y_test: list[int],
    probabilities: np.ndarray,
) -> None:
    predictions = (probabilities >= 0.5).astype(int)
    confidence = np.maximum(probabilities, 1 - probabilities)
    wrong = np.flatnonzero(predictions != np.asarray(y_test))
    highest_confidence = wrong[np.argsort(-confidence[wrong])[:3]]
    lines = [
        "# Trīs kļūdas ar vislielāko pārliecību",
        "",
        "Katram piemēram norādīti modeļa spēcīgākie pozitīvie un negatīvie TF-IDF signāli. "
        "Tie palīdz izvērtēt, vai kļūdu varētu izraisīt sarkasms, noliegums, jaukta atsauksme "
        "vai datu kopas marķējums; signāli paši par sevi nepierāda kļūdas cēloni.",
        "",
    ]
    for rank, index in enumerate(highest_confidence, start=1):
        positive, negative = top_terms(model, clean_text(raw_test[index]))
        if predictions[index] == 1:
            evidence = ", ".join(positive[:3]) if positive else "pozitīvās pazīmes"
            explanation = (
                f"Pozitīvo prognozi veicināja {evidence}, lai gan atsauksmes patiesā klase ir "
                f"negatīva. Pozitīvie vārdi var attiekties uz citām filmām vai būt daļa no "
                f"jaukta vērtējuma; iespējams arī datu marķējuma troksnis."
            )
        else:
            evidence = ", ".join(negative[:3]) if negative else "negatīvās pazīmes"
            explanation = (
                f"Negatīvo prognozi veicināja {evidence}, lai gan atsauksmes patiesā klase ir "
                f"pozitīva. Tas var norādīt uz jauktu viedokli, sarkasmu vai neatbilstību starp "
                f"tekstu un datu kopas marķējumu."
            )
        lines.extend(
            [
                f"## {rank}. Testa atsauksme #{index}",
                "",
                f"- Patiesā klase: **{LABELS[int(y_test[index])]}**",
                f"- Prognoze: **{LABELS[int(predictions[index])]}** "
                f"(pārliecība {confidence[index]:.1%})",
                f"- Pozitīvie signāli: {', '.join(positive) if positive else 'nav'}",
                f"- Negatīvie signāli: {', '.join(negative) if negative else 'nav'}",
                f"- Iespējamais skaidrojums: {explanation}",
                "",
                "> " + clean_text(raw_test[index]),
                "",
            ]
        )
    (REPORT_DIR / "errors.md").write_text("\n".join(lines), encoding="utf-8")


def render_review_xray(model: Pipeline, review: str) -> str:
    """Iekrāso vārdus pēc loģistiskā modeļa unigrammu svara."""
    vectorizer = model.named_steps["tfidf"]
    classifier = model.named_steps["classifier"]
    coefficients = classifier.coef_[0]
    weights = {
        word: float(coefficients[index])
        for word, index in vectorizer.vocabulary_.items()
        if " " not in word
    }
    scale = max(float(np.percentile(np.abs(list(weights.values())), 95)), 1e-9)
    token_pattern = re.compile(r"\b\w\w+\b")
    parts = []
    previous_end = 0
    for match in token_pattern.finditer(review):
        parts.append(html.escape(review[previous_end:match.start()]))
        word = match.group()
        weight = weights.get(word.lower(), 0.0)
        if weight > 0:
            color = "46,157,79"
        elif weight < 0:
            color = "209,69,59"
        else:
            color = "128,137,150"
        opacity = 0.12 + min(abs(weight) / scale, 1.0) * 0.55 if weight else 0.08
        title = f"Modeļa unigrammas svars: {weight:+.3f}"
        parts.append(
            f'<span class="xray-word" style="background:rgba({color},{opacity:.2f})" '
            f'title="{html.escape(title, quote=True)}">{html.escape(word)}</span>'
        )
        previous_end = match.end()
    parts.append(html.escape(review[previous_end:]))
    return "".join(parts)


def write_results(results: list[Result]) -> None:
    rows = [
        "# Eksperimentu rezultāti",
        "",
        "| Modelis | Accuracy | F1-score | Pazīmes | Laiks |",
        "|---|---:|---:|---:|---:|",
    ]
    rows.extend(
        f"| {r.name} | {r.accuracy:.4f} | {r.f1:.4f} | {r.features:,} | {r.seconds:.1f}s |"
        for r in results
    )
    (REPORT_DIR / "results.md").write_text("\n".join(rows) + "\n", encoding="utf-8")


def write_html_report(results: list[Result], model: Pipeline) -> Path:
    """Izveido vienu HTML atskaiti ar rezultātiem, kļūdu analīzi un iegultiem grafikiem."""
    images = (
        ("1_top_words.png", "Svarīgākie pozitīvie un negatīvie vārdi"),
        ("2_confusion_matrix.png", "Testa kopas kļūdu matrica"),
        ("3_experiments.png", "Modeļu un eksperimentu salīdzinājums"),
        ("4_confidence_histogram.png", "Pareizo un kļūdaino prognožu pārliecības sadalījums"),
        ("5_roc_pr.png", "ROC un Precision-Recall līknes"),
        ("6_length_effect.png", "Atsauksmes garuma ietekme uz modeli"),
        ("7_wordcloud_positive.png", "Pozitīvo atsauksmju vārdu mākonis"),
        ("8_wordcloud_negative.png", "Negatīvo atsauksmju vārdu mākonis"),
    )
    figures = []
    for filename, caption in images:
        image_data = base64.b64encode((REPORT_DIR / filename).read_bytes()).decode("ascii")
        figures.append(
            f'<figure><img src="data:image/png;base64,{image_data}" '
            f'alt="{html.escape(caption)}"><figcaption>{html.escape(caption)}</figcaption></figure>'
        )

    table_rows = "".join(
        "<tr>"
        f"<td>{html.escape(result.name)}</td>"
        f"<td>{result.accuracy:.4f}</td>"
        f"<td>{result.f1:.4f}</td>"
        f"<td>{result.features:,}</td>"
        f"<td>{result.seconds:.1f}s</td>"
        "</tr>"
        for result in results
    )

    error_html = []
    for line in (REPORT_DIR / "errors.md").read_text(encoding="utf-8").splitlines():
        escaped = html.escape(line)
        if line.startswith("# "):
            error_html.append(f"<h2>{html.escape(line[2:])}</h2>")
        elif line.startswith("## "):
            error_html.append(f"<h3>{html.escape(line[3:])}</h3>")
        elif line.startswith("- "):
            content = html.escape(line[2:]).replace("**", "")
            error_html.append(f'<p class="error-detail">{content}</p>')
        elif line.startswith("> "):
            error_html.append(f"<blockquote>{html.escape(line[2:])}</blockquote>")
        elif line:
            error_html.append(f"<p>{escaped}</p>")

    final = results[-1]
    example_xray = render_review_xray(model, EXAMPLE_REVIEW)
    client_script = """
document.getElementById("review-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const review = document.getElementById("review-text").value;
  const status = document.getElementById("request-status");
  const result = document.getElementById("analysis-result");
  status.textContent = "Analizē atsauksmi...";
  result.replaceChildren();
  try {
    const response = await fetch("/analyze", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({review})
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Neizdevās analizēt atsauksmi.");
    status.textContent = "";
    const heading = document.createElement("h3");
    heading.textContent = "Prognozētais noskaņojums: " + data.label;
    result.append(heading);
    const probabilities = document.createElement("p");
    probabilities.textContent =
      "Pozitīva: " + data.positive_probability + "%; negatīva: " +
      data.negative_probability + "%; pārliecība: " + data.confidence + "%.";
    result.append(probabilities);
    for (const [title, terms] of [
      ["Pozitīvie signāli", data.positive_terms],
      ["Negatīvie signāli", data.negative_terms]
    ]) {
      const line = document.createElement("p");
      line.textContent = title + ": " + (terms.join(", ") || "nav izteiktu signālu");
      result.append(line);
    }
    const xrayHeading = document.createElement("h4");
    xrayHeading.textContent = "Jūsu atsauksmes teksta rentgens";
    result.append(xrayHeading);
    const xray = document.createElement("div");
    xray.className = "xray-text";
    xray.innerHTML = data.xray;
    result.append(xray);
  } catch (error) {
    status.textContent = error.message;
  }
});
"""
    report = f"""<!doctype html>
<html lang="lv">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>IMDB sentimenta modeļa atskaite</title>
  <style>
    :root {{ color-scheme: light; font-family: system-ui, Segoe UI, sans-serif; color: #202735; }}
    body {{ margin: 0; background: #f3f5f8; line-height: 1.55; }}
    main {{ max-width: 1100px; margin: 0 auto; padding: 2rem 1.25rem 4rem; }}
    h1, h2 {{ color: #183153; }}
    section, .summary {{ background: white; border-radius: 12px; padding: 1.25rem; margin: 1rem 0; }}
    .summary {{ border-left: 6px solid #3b9b5f; }}
    .summary strong {{ font-size: 1.25rem; }}
    .table-wrap {{ overflow-x: auto; }}
    table {{ border-collapse: collapse; width: 100%; }}
    th, td {{ border-bottom: 1px solid #e1e5eb; padding: .65rem; text-align: left; }}
    th {{ background: #eef2f7; }}
    figure {{ margin: 1.5rem 0; }}
    img {{ display: block; width: 100%; height: auto; border: 1px solid #e1e5eb; }}
    figcaption {{ color: #5b6573; font-size: .92rem; margin-top: .4rem; }}
    .error-detail {{ margin: .35rem 0; }}
    textarea {{ box-sizing: border-box; width: 100%; min-height: 8rem; padding: .8rem;
      font: inherit; border: 1px solid #aeb8c5; border-radius: 6px; }}
    button {{ margin-top: .6rem; padding: .7rem 1rem; border: 0; border-radius: 6px;
      background: #245da8; color: white; font: inherit; cursor: pointer; }}
    .xray-text {{ padding: 1rem; background: #f7f8fa; border-radius: 6px; overflow-wrap: anywhere; }}
    .xray-word {{ border-radius: 3px; padding: 1px 2px; }}
    #request-status {{ color: #a33; }}
    blockquote {{ max-height: 18rem; overflow: auto; margin: .8rem 0 1.5rem; padding: 1rem;
      background: #f5f7fa; border-left: 4px solid #9aa8bb; overflow-wrap: anywhere; }}
    @media (min-width: 850px) {{ .charts {{ display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; }} }}
  </style>
</head>
<body>
<main>
  <h1>IMDB filmu atsauksmju sentimenta klasifikators</h1>
  <p>Modelis klasificē angļu valodas filmu atsauksmes: 0 — negatīva, 1 — pozitīva.</p>
  <div class="summary"><strong>Gala modeļa accuracy: {final.accuracy:.2%}</strong>
    <br>F1-score: {final.f1:.2%}; TF-IDF bigrammas un loģistiskā regresija.</div>
  <section id="review-tool">
    <h2>Ievadi atsauksmi analīzei</h2>
    <p>Šis modelis nosaka pozitīvu vai negatīvu sentimentu, nevis atsevišķas emociju kategorijas.
      Ievadi atsauksmi angļu valodā.</p>
    <form id="review-form">
      <label for="review-text">Filmas atsauksme</label>
      <textarea id="review-text" maxlength="5000" required
        placeholder="Ieraksti savu filmas atsauksmi angļu valodā..."></textarea>
      <button type="submit">Analizēt atsauksmi</button>
    </form>
    <p id="request-status" role="status"></p>
    <div id="analysis-result" aria-live="polite"></div>
  </section>
  <section>
    <h2>Teksta rentgena piemērs</h2>
    <p><strong>Piemēra atsauksme:</strong> {html.escape(EXAMPLE_REVIEW)}</p>
    <p>Zaļš vārds veicina pozitīvu prognozi, sarkans — negatīvu. Uzbraucot uz vārda,
      redzams tā unigrammas svars. Gala modelis izmanto arī vārdu pārus, tāpēc rentgens
      ir skaidrojums, nevis pilns modeļa lēmuma atspoguļojums.</p>
    <div class="xray-text">{example_xray}</div>
  </section>
  <section><h2>Eksperimentu rezultāti</h2>
    <div class="table-wrap"><table>
      <thead><tr><th>Modelis</th><th>Accuracy</th><th>F1-score</th>
      <th>Pazīmes</th><th>Laiks</th></tr></thead>
      <tbody>{table_rows}</tbody>
    </table></div>
  </section>
  <section><h2>Diagrammas</h2><div class="charts">{''.join(figures)}</div></section>
  <section><h2>Kļūdu analīze</h2>{''.join(error_html)}</section>
  <script>{client_script}</script>
</main>
</body>
</html>
"""
    report_path = REPORT_DIR / "report.html"
    report_path.write_text(report, encoding="utf-8")
    return report_path


def save_graphs(
    model: Pipeline,
    results: list[Result],
    y_test: list[int],
    probabilities: np.ndarray,
    test_texts: list[str],
    training_texts: list[str],
    training_labels: list[int],
) -> None:
    import matplotlib.pyplot as plt
    from wordcloud import WordCloud

    prediction = (probabilities >= 0.5).astype(int)

    vectorizer = model.named_steps["tfidf"]
    classifier = model.named_steps["classifier"]
    names = vectorizer.get_feature_names_out()
    coefficients = classifier.coef_[0]
    order = np.argsort(coefficients)
    selected = np.concatenate((order[:15], order[-15:]))
    fig, axis = plt.subplots(figsize=(10, 9))
    axis.barh(
        np.arange(30),
        coefficients[selected],
        color=["#c74440"] * 15 + ["#3b9b5f"] * 15,
    )
    axis.set_yticks(np.arange(30), names[selected])
    axis.axvline(0, color="black", linewidth=0.8)
    axis.set_xlabel("Loģistiskās regresijas koeficients")
    axis.set_title("15 spēcīgākie negatīvie un pozitīvie vārdi/frāzes")
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "1_top_words.png", dpi=140)
    plt.close(fig)

    matrix = confusion_matrix(y_test, prediction, labels=[0, 1])
    fig, axis = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=LABELS,
    ).plot(ax=axis, cmap="Blues", values_format="d", colorbar=False)
    axis.set_title("Kļūdu matrica")
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "2_confusion_matrix.png", dpi=140)
    plt.close(fig)

    positions = np.arange(len(results))
    width = 0.38
    fig, axis = plt.subplots(figsize=(12, 6))
    accuracy_bars = axis.bar(
        positions - width / 2, [item.accuracy for item in results], width, label="Accuracy"
    )
    f1_bars = axis.bar(
        positions + width / 2, [item.f1 for item in results], width, label="F1-score"
    )
    axis.bar_label(accuracy_bars, fmt="%.3f", fontsize=7, padding=2)
    axis.bar_label(f1_bars, fmt="%.3f", fontsize=7, padding=2)
    axis.set_xticks(positions, [item.name for item in results], rotation=20, ha="right")
    axis.set_ylim(0, 1)
    axis.set_ylabel("Rezultāts uz testa kopas")
    axis.set_title("Modeļu un eksperimentu salīdzinājums")
    axis.legend()
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "3_experiments.png", dpi=140)
    plt.close(fig)

    confidence = np.maximum(probabilities, 1 - probabilities)
    correct = prediction == np.asarray(y_test)
    bins = np.linspace(0, 1, 21)
    fig, axis = plt.subplots(figsize=(9, 5))
    axis.axvspan(0.5, 0.55, color="#e0a030", alpha=0.18, label="Šaubu zona (45–55%)")
    axis.hist(
        confidence[correct],
        bins=bins,
        color="#3b9b5f",
        alpha=0.75,
        label="Pareizas prognozes",
    )
    axis.hist(
        confidence[~correct],
        bins=bins,
        color="#c74440",
        alpha=0.8,
        label="Kļūdainas prognozes",
    )
    axis.set_xlim(0, 1)
    axis.set_xlabel("Pārliecība par prognozēto klasi (0–1)")
    axis.set_ylabel("Atsauksmju skaits")
    axis.set_title("Pareizo un kļūdaino prognožu pārliecības sadalījums")
    axis.legend()
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "4_confidence_histogram.png", dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    RocCurveDisplay.from_predictions(y_test, probabilities, ax=axes[0], name="Gala modelis")
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=1)
    axes[0].set_title("ROC līkne")
    PrecisionRecallDisplay.from_predictions(
        y_test,
        probabilities,
        ax=axes[1],
        name="Gala modelis",
    )
    axes[1].set_title("Precision-Recall līkne")
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "5_roc_pr.png", dpi=140)
    plt.close(fig)

    lengths = np.array([len(text.split()) for text in test_texts])
    length_edges = (100, 200, 300, 500)
    length_names = ("<100", "100–199", "200–299", "300–499", "500+")
    length_groups = np.digitize(lengths, length_edges)
    actual = np.asarray(y_test)
    length_accuracy = []
    positive_share = []
    group_sizes = []
    for group in range(len(length_names)):
        selected_group = length_groups == group
        group_sizes.append(int(selected_group.sum()))
        if selected_group.any():
            length_accuracy.append(float(np.mean(prediction[selected_group] == actual[selected_group])))
            positive_share.append(float(actual[selected_group].mean()))
        else:
            length_accuracy.append(float("nan"))
            positive_share.append(float("nan"))

    positions = np.arange(len(length_names))
    fig, axis = plt.subplots(figsize=(9, 5))
    axis.bar(positions, length_accuracy, color="#3b6fd1", label="Accuracy")
    axis.plot(positions, positive_share, "o-", color="#3b9b5f", label="Pozitīvo atsauksmju īpatsvars")
    for position, (score, size) in enumerate(zip(length_accuracy, group_sizes)):
        if size:
            axis.text(position, 0.04, f"n={size:,}", ha="center", color="white", fontsize=8)
            axis.text(position, score + 0.015, f"{score:.3f}", ha="center", fontsize=8)
    axis.set_xticks(positions, length_names)
    axis.set_ylim(0, 1.05)
    axis.set_xlabel("Atsauksmes garums (vārdi)")
    axis.set_ylabel("Accuracy / pozitīvo atsauksmju īpatsvars")
    axis.set_title("Atsauksmes garuma ietekme uz modeļa rezultātu")
    axis.legend()
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "6_length_effect.png", dpi=140)
    plt.close(fig)

    train_labels = np.asarray(training_labels)
    class_reviews = (
        (
            1,
            "Pozitīvo atsauksmju vārdu mākonis",
            " ".join(text for text, label in zip(training_texts, train_labels) if label == 1),
            "Greens",
            "7_wordcloud_positive.png",
        ),
        (
            0,
            "Negatīvo atsauksmju vārdu mākonis",
            " ".join(text for text, label in zip(training_texts, train_labels) if label == 0),
            "Reds",
            "8_wordcloud_negative.png",
        ),
    )
    for _, title, text, colormap, filename in class_reviews:
        cloud = WordCloud(
            width=1200,
            height=650,
            background_color="white",
            stopwords=set(SAFE_STOP_WORDS),
            colormap=colormap,
            random_state=RANDOM_STATE,
        ).generate(text)
        fig, axis = plt.subplots(figsize=(12, 6.5))
        axis.imshow(cloud, interpolation="bilinear")
        axis.set_title(title)
        axis.axis("off")
        fig.tight_layout()
        fig.savefig(REPORT_DIR / filename, dpi=140)
        plt.close(fig)

def predict_review(model: Pipeline, review: str) -> tuple[int, float]:
    probabilities = model.predict_proba([clean_text(review)])[0]
    label = int(np.argmax(probabilities))
    return label, float(probabilities[label])


def run_web_server(model: Pipeline, port: int = 8765) -> None:
    report_path = REPORT_DIR / "report.html"
    if not report_path.exists():
        raise FileNotFoundError("HTML atskaite nav atrasta. Vispirms palaid pilno apmācību.")

    class ReviewHandler(BaseHTTPRequestHandler):
        def send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path not in ("/", "/report.html"):
                self.send_json(404, {"error": "Lapa nav atrasta."})
                return
            body = report_path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            if self.path != "/analyze":
                self.send_json(404, {"error": "Adrese nav atrasta."})
                return
            try:
                content_length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self.send_json(400, {"error": "Nederīgs pieprasījuma izmērs."})
                return
            if content_length <= 0 or content_length > 24000:
                self.send_json(413, {"error": "Atsauksmei jābūt īsākai par 5000 rakstzīmēm."})
                return
            try:
                payload = json.loads(self.rfile.read(content_length))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self.send_json(400, {"error": "Pieprasījuma JSON nav derīgs."})
                return
            if not isinstance(payload, dict) or not isinstance(payload.get("review"), str):
                self.send_json(400, {"error": "Pieprasījumā jāiekļauj atsauksmes teksts."})
                return
            review = payload["review"].strip()
            if not review:
                self.send_json(400, {"error": "Ievadi atsauksmes tekstu."})
                return
            if len(review) > 5000:
                self.send_json(413, {"error": "Atsauksme nedrīkst pārsniegt 5000 rakstzīmes."})
                return

            cleaned = clean_text(review)
            probabilities = model.predict_proba([cleaned])[0]
            label = int(np.argmax(probabilities))
            positive_terms, negative_terms = top_terms(model, cleaned)
            self.send_json(
                200,
                {
                    "label": LABELS[label],
                    "confidence": round(float(probabilities[label]) * 100, 1),
                    "positive_probability": round(float(probabilities[1]) * 100, 1),
                    "negative_probability": round(float(probabilities[0]) * 100, 1),
                    "positive_terms": positive_terms,
                    "negative_terms": negative_terms,
                    "xray": render_review_xray(model, review),
                },
            )

        def log_message(self, format: str, *args: Any) -> None:
            print(f"[web] {self.address_string()} - {format % args}")

    server = ThreadingHTTPServer(("127.0.0.1", port), ReviewHandler)
    url = f"http://127.0.0.1:{port}/"
    print(f"Atver pārlūkā: {url} (apturēt ar Ctrl+C)")
    webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nWeb lietotne apturēta.")
    finally:
        server.server_close()


def interactive_loop(model: Pipeline) -> None:
    print("\nIeraksti atsauksmi angļu valodā (tukša rinda, lai izietu).")
    while True:
        try:
            review = input("\nAtsauksme> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not review:
            return
        label, confidence = predict_review(model, review)
        print(f"Prognoze: {LABELS[label]}, pārliecība: {confidence:.1%}")


def main() -> None:
    parser = argparse.ArgumentParser(description="IMDB atsauksmju sentimenta klasifikators")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--interactive",
        action="store_true",
        help="ielādē saglabāto modeli vai apmāca to un sāk interaktīvu pārbaudi",
    )
    mode.add_argument(
        "--web",
        action="store_true",
        help="atver HTML lietotni atsauksmju ievadei un teksta rentgenam",
    )
    parser.add_argument("--port", type=int, default=8765, help="vietējās HTML lietotnes ports")
    args = parser.parse_args()
    matplotlib.use("Agg")

    if args.interactive and MODEL_PATH.exists():
        interactive_loop(joblib.load(MODEL_PATH))
        return
    if args.web and MODEL_PATH.exists():
        run_web_server(joblib.load(MODEL_PATH), args.port)
        return

    raw_train, y_train, raw_test, y_test = get_imdb_data()
    print(f"Treniņa atsauksmes: {len(raw_train):,}; testa atsauksmes: {len(raw_test):,}")
    show_training_samples(raw_train, y_train)
    x_train = [clean_text(text) for text in raw_train]
    x_test = [clean_text(text) for text in raw_test]

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    results, model = evaluate_experiments(x_train, y_train, x_test, y_test)
    probabilities = model.predict_proba(x_test)[:, 1]
    write_results(results)
    write_error_analysis(model, raw_test, y_test, probabilities)
    save_graphs(model, results, y_test, probabilities, raw_test, x_train, y_train)
    html_report_path = write_html_report(results, model)
    joblib.dump(model, MODEL_PATH)

    final = results[-1]
    print(
        f"\nGala modelis: accuracy={final.accuracy:.4f}, F1={final.f1:.4f}. "
        f"HTML atskaite: {html_report_path}"
    )
    if args.web:
        run_web_server(model, args.port)
    elif args.interactive:
        interactive_loop(model)


if __name__ == "__main__":
    main()
