"""IMDB atsauksmju sentimenta klasifikators un eksperimentu atskaite.

Palaišana no repozitorija saknes vai šīs mapes:
    python imdb/AnastasijaPlotnikova/sentiment.py
    python imdb/AnastasijaPlotnikova/sentiment.py --interactive
    python imdb/AnastasijaPlotnikova/sentiment.py --show
"""
from __future__ import annotations

import argparse
import html
import random
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np

HERE = Path(__file__).resolve().parent
IMDB_DIR = HERE.parent
REPORT_DIR = HERE / "report"
MODEL_PATH = HERE / "model.joblib"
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
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.naive_bayes import MultinomialNB  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.svm import LinearSVC  # noqa: E402

RANDOM_STATE = 42
CLASS_NAMES = ["Negatīva (0)", "Pozitīva (1)"]
HTML_TAG = re.compile(r"<[^>]+>")
WHITESPACE = re.compile(r"\s+")
NEGATIONS = {"not", "no", "nor", "never", "nothing", "none", "nobody",
             "neither", "nowhere", "cannot", "without"}
SAFE_STOP_WORDS = sorted(ENGLISH_STOP_WORDS - NEGATIONS)
FINAL_VECTOR_PARAMS = {
    "ngram_range": (1, 2),
    "min_df": 2,
    "max_df": 0.9,
    "sublinear_tf": True,
}


@dataclass
class ExperimentResult:
    name: str
    accuracy: float
    f1: float
    feature_count: int
    duration: float


def clean_text(text: str) -> str:
    """Atkodē HTML, noņem tagus, normalizē atstarpes un burtu reģistru."""
    text = html.unescape(str(text))
    text = HTML_TAG.sub(" ", text)
    return WHITESPACE.sub(" ", text).strip().lower()


def show_random_samples(texts: list[str], labels: list[int]) -> None:
    print("\n=== 1. solis: četri nejauši treniņa ieraksti ===")
    rng = random.Random(RANDOM_STATE)
    for index in rng.sample(range(len(texts)), min(4, len(texts))):
        label = "pozitīva" if labels[index] == 1 else "negatīva"
        print(f"\n[{index}] Klase: {label} ({labels[index]})")
        print("Pirms:", texts[index][:250].replace("\n", " "), "...")
        print("Pēc:  ", clean_text(texts[index])[:250], "...")


def make_model(classifier, **vectorizer_params) -> Pipeline:
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(**vectorizer_params)),
            ("classifier", classifier),
        ]
    )


def make_logistic_regression(C: float) -> LogisticRegression:
    """Saglabā C regularizāciju arī scikit-learn versijā ar jauno alpha parametru."""
    params = (
        {"alpha": 1.0 / C}
        if "alpha" in LogisticRegression().get_params()
        else {"C": C}
    )
    return LogisticRegression(max_iter=2000, **params)


def evaluate(
    name: str,
    model: Pipeline,
    train_texts: list[str],
    train_labels: list[int],
    test_texts: list[str],
    test_labels: list[int],
) -> ExperimentResult:
    started = time.perf_counter()
    model.fit(train_texts, train_labels)
    predictions = model.predict(test_texts)
    result = ExperimentResult(
        name=name,
        accuracy=accuracy_score(test_labels, predictions),
        f1=f1_score(test_labels, predictions),
        feature_count=len(model.named_steps["tfidf"].vocabulary_),
        duration=time.perf_counter() - started,
    )
    print(
        f"{name:<34} accuracy={result.accuracy:.4f}  "
        f"F1={result.f1:.4f}  pazīmes={result.feature_count:,}  "
        f"laiks={result.duration:.1f}s"
    )
    return result


def choose_regularization(
    texts: list[str], labels: list[int]
) -> float:
    """Izvēlas C validācijas daļā, neizmantojot testa kopu."""
    train_x, valid_x, train_y, valid_y = train_test_split(
        texts,
        labels,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=labels,
    )
    best_c, best_accuracy = 1.0, -1.0
    print("\nC izvēle validācijas kopā:")
    for candidate in (1.0, 4.0, 10.0, 30.0):
        model = make_model(
            make_logistic_regression(candidate),
            **FINAL_VECTOR_PARAMS,
        )
        model.fit(train_x, train_y)
        accuracy = accuracy_score(valid_y, model.predict(valid_x))
        print(f"  C={candidate:g}: accuracy={accuracy:.4f}")
        if accuracy > best_accuracy:
            best_c, best_accuracy = candidate, accuracy
    return best_c


def run_experiments(train_x, train_y, test_x, test_y):
    results: list[ExperimentResult] = []
    experiments = [
        (
            "Bāzes modelis: 1-gramma, 5k",
            make_logistic_regression(1.0),
            {"ngram_range": (1, 1), "max_features": 5000},
        ),
        (
            "Bigrammas: 1-2, 20k",
            make_logistic_regression(1.0),
            {"ngram_range": (1, 2), "max_features": 20000},
        ),
        (
            "Lielāka vārdnīca: 50k, min_df=2",
            make_logistic_regression(1.0),
            {"ngram_range": (1, 2), "max_features": 50000, "min_df": 2},
        ),
        (
            "Stop-vārdi: english",
            make_logistic_regression(1.0),
            {"ngram_range": (1, 2), "min_df": 2, "stop_words": "english"},
        ),
        (
            "Stop-vārdi, saglabājot noliegumus",
            make_logistic_regression(1.0),
            {"ngram_range": (1, 2), "min_df": 2, "stop_words": SAFE_STOP_WORDS},
        ),
        (
            "Naive Bayes: 1-2, min_df=2",
            MultinomialNB(alpha=0.1),
            {"ngram_range": (1, 2), "min_df": 2},
        ),
        (
            "LinearSVC: 1-2, min_df=2",
            LinearSVC(C=0.5),
            {"ngram_range": (1, 2), "min_df": 2},
        ),
    ]
    for name, classifier, vector_params in experiments:
        results.append(
            evaluate(
                name,
                make_model(classifier, **vector_params),
                train_x,
                train_y,
                test_x,
                test_y,
            )
        )

    best_c = choose_regularization(train_x, train_y)
    final_model = make_model(
        make_logistic_regression(best_c),
        **FINAL_VECTOR_PARAMS,
    )
    results.append(
        evaluate(
            f"Uzlabots LR: bigrammas, C={best_c:g}",
            final_model,
            train_x,
            train_y,
            test_x,
            test_y,
        )
    )
    return results, final_model


def predict_review(model: Pipeline, text: str) -> tuple[int, float]:
    """Atgriež prognozēto klasi un šīs klases pārliecību procentos."""
    probabilities = model.predict_proba([clean_text(text)])[0]
    label = int(np.argmax(probabilities))
    return label, float(probabilities[label] * 100)


def interactive_check(model: Pipeline) -> None:
    print("\nIevadi atsauksmi angļu valodā (tukša rinda — iziet).")
    while True:
        try:
            review = input("\nAtsauksme> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not review:
            return
        label, confidence = predict_review(model, review)
        print(f"Prognoze: {CLASS_NAMES[label]}; pārliecība: {confidence:.1f}%")


def save_experiment_report(results: list[ExperimentResult]) -> None:
    lines = [
        "# Eksperimentu rezultāti",
        "",
        "| Eksperiments | Accuracy | F1-score | Pazīmju skaits | Laiks (s) |",
        "|---|---:|---:|---:|---:|",
    ]
    for result in results:
        lines.append(
            f"| {result.name} | {result.accuracy:.4f} | {result.f1:.4f} "
            f"| {result.feature_count:,} | {result.duration:.1f} |"
        )
    baseline, best = results[0], max(results, key=lambda item: item.accuracy)
    lines.extend(
        [
            "",
            f"Precizitātes izmaiņa no bāzes modeļa līdz labākajam: "
            f"{(best.accuracy - baseline.accuracy) * 100:+.2f} procentpunkti.",
            "",
            "Visi eksperimenti ir novērtēti uz norādītās testa kopas. "
            "C parametrs uzlabotajam modelim izvēlēts atsevišķā validācijas kopā "
            "no treniņa datiem.",
            "",
        ]
    )
    (REPORT_DIR / "results.md").write_text("\n".join(lines), encoding="utf-8")


def top_feature_contributions(model: Pipeline, text: str, limit: int = 5):
    vectorizer = model.named_steps["tfidf"]
    classifier = model.named_steps["classifier"]
    row = vectorizer.transform([text])
    contributions = row.multiply(classifier.coef_[0]).tocsr()
    names = vectorizer.get_feature_names_out()
    pairs = sorted(
        zip((names[index] for index in contributions.indices), contributions.data),
        key=lambda item: item[1],
    )
    negative = [(word, float(value)) for word, value in pairs[:limit] if value < 0]
    positive = [(word, float(value)) for word, value in reversed(pairs) if value > 0][:limit]
    return positive, negative


def explain_errors(model: Pipeline, raw_texts, labels, probabilities):
    predictions = (probabilities >= 0.5).astype(int)
    confidence = np.maximum(probabilities, 1 - probabilities)
    wrong = np.flatnonzero(predictions != labels)
    worst = wrong[np.argsort(-confidence[wrong])[:3]]
    lines = [
        "# Trīs pārliecinātākās modeļa kļūdas",
        "",
        "Pārliecība ir modeļa prognozētās klases varbūtība. Vārdu svari parāda "
        "pazīmes, kas virzīja prognozi; tie neapstiprina sarkasmu vai marķējuma kļūdu.",
        "",
    ]
    for rank, index in enumerate(worst, start=1):
        positive, negative = top_feature_contributions(model, clean_text(raw_texts[index]))
        predicted = int(predictions[index])
        lines.extend(
            [
                f"## {rank}. Testa ieraksts #{index}",
                "",
                f"- Patiesā klase: **{CLASS_NAMES[int(labels[index])]}**",
                f"- Prognoze: **{CLASS_NAMES[predicted]}** "
                f"(pārliecība {confidence[index] * 100:.1f}%)",
                f"- Teksts: {clean_text(raw_texts[index])[:1200]}",
                f"- Pozitīvie modeļa signāli: "
                f"{', '.join(f'{word} ({value:+.3f})' for word, value in positive) or 'nav'}",
                f"- Negatīvie modeļa signāli: "
                f"{', '.join(f'{word} ({value:+.3f})' for word, value in negative) or 'nav'}",
            ]
        )
        if re.search(r"\b\d+(?:\.\d+)?\s*/\s*10\b", raw_texts[index]):
            explanation = "Atsauksmē ir skaitlisks vērtējums; TF-IDF modelis to var neinterpretēt kā vērtējuma skalu."
        elif positive and negative:
            explanation = (
                "Tekstā ir abu sentimentu pazīmes. Vārdu maisa modelis nespēj droši "
                "noteikt, kurš viedoklis ir galvenais, vai ko noliegums maina."
            )
        else:
            explanation = (
                "Modeļa spēcīgākās pazīmes nesakrīt ar patieso klasi. "
                "Iespējamie iemesli ir netiešs konteksts, salīdzinājums ar citu filmu, "
                "sarkasms vai datu kopas marķējuma troksnis; pārbaudi pašu atsauksmi."
            )
        lines.extend([f"- Iespējamais skaidrojums: {explanation}", ""])
    if not len(worst):
        lines.append("Testa kopā nav kļūdainu prognožu.")
    (REPORT_DIR / "errors.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return worst


def plot_top_words(model: Pipeline) -> None:
    import matplotlib.pyplot as plt

    names = model.named_steps["tfidf"].get_feature_names_out()
    weights = model.named_steps["classifier"].coef_[0]
    selected = np.concatenate((np.argsort(weights)[:15], np.argsort(weights)[-15:]))
    colors = ["#d1453b"] * 15 + ["#2e9d4f"] * 15
    fig, axis = plt.subplots(figsize=(10, 9))
    axis.barh(np.arange(30), weights[selected], color=colors)
    axis.set_yticks(np.arange(30), names[selected])
    axis.axvline(0, color="black", linewidth=0.8)
    axis.set_xlabel("Loģistiskās regresijas koeficients")
    axis.set_title("15 spēcīgākie negatīvie un pozitīvie vārdi/frāzes")
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "1_top_words.png", dpi=140)
    plt.close(fig)


def plot_confusion(labels, predictions) -> None:
    import matplotlib.pyplot as plt

    matrix = confusion_matrix(labels, predictions)
    tn, fp, fn, tp = matrix.ravel()
    fig, axis = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(matrix, display_labels=CLASS_NAMES).plot(
        ax=axis, cmap="Blues", values_format="d", colorbar=False
    )
    axis.set_title(f"Kļūdu matrica: TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "2_confusion_matrix.png", dpi=140)
    plt.close(fig)


def plot_experiments(results: list[ExperimentResult]) -> None:
    import matplotlib.pyplot as plt

    positions = np.arange(len(results))
    width = 0.38
    fig, axis = plt.subplots(figsize=(13, 6))
    accuracy = axis.bar(
        positions - width / 2,
        [result.accuracy for result in results],
        width,
        label="Accuracy",
        color="#3b6fd1",
    )
    f1 = axis.bar(
        positions + width / 2,
        [result.f1 for result in results],
        width,
        label="F1-score",
        color="#e0a030",
    )
    axis.bar_label(accuracy, fmt="%.3f", fontsize=7, padding=2)
    axis.bar_label(f1, fmt="%.3f", fontsize=7, padding=2)
    axis.axhline(0.88, color="gray", linestyle="--", label="88% mērķis")
    axis.set_xticks(positions, [result.name for result in results], rotation=25, ha="right")
    axis.set_ylim(0, 1.05)
    axis.set_ylabel("Rezultāts testa kopā")
    axis.set_title("Modeļu un teksta apstrādes eksperimentu salīdzinājums")
    axis.legend()
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "3_experiments.png", dpi=140)
    plt.close(fig)


def plot_confidence(labels, probabilities) -> None:
    import matplotlib.pyplot as plt

    predictions = (probabilities >= 0.5).astype(int)
    confidence = np.maximum(probabilities, 1 - probabilities)
    correct = predictions == labels
    fig, axis = plt.subplots(figsize=(8, 5))
    bins = np.linspace(0.5, 1.0, 21)
    axis.hist(confidence[correct], bins=bins, alpha=0.75, label="Pareizas", color="#2e9d4f")
    axis.hist(confidence[~correct], bins=bins, alpha=0.8, label="Kļūdainas", color="#d1453b")
    axis.set_xlabel("Prognozētās klases pārliecība")
    axis.set_ylabel("Atsauksmju skaits")
    axis.set_title("Modeļa pārliecības sadalījums")
    axis.legend()
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "4_confidence.png", dpi=140)
    plt.close(fig)


def plot_roc_pr(labels, probabilities) -> None:
    import matplotlib.pyplot as plt

    fig, (roc_axis, pr_axis) = plt.subplots(1, 2, figsize=(11, 4.8))
    RocCurveDisplay.from_predictions(
        labels, probabilities, ax=roc_axis, name="Gala loģistiskais regresijas modelis"
    )
    roc_axis.plot([0, 1], [0, 1], "k--", linewidth=0.8)
    roc_axis.set_title("ROC līkne")
    PrecisionRecallDisplay.from_predictions(
        labels, probabilities, ax=pr_axis, name="Gala loģistiskais regresijas modelis"
    )
    pr_axis.set_title("Precision-Recall līkne")
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "5_roc_pr.png", dpi=140)
    plt.close(fig)


def plot_wordclouds(model: Pipeline) -> None:
    from wordcloud import WordCloud
    import matplotlib.pyplot as plt

    names = model.named_steps["tfidf"].get_feature_names_out()
    weights = model.named_steps["classifier"].coef_[0]
    positive = {str(names[index]): float(weight) for index, weight in enumerate(weights) if weight > 0}
    negative = {str(names[index]): float(-weight) for index, weight in enumerate(weights) if weight < 0}
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    WordCloud(width=700, height=400, background_color="white", colormap="Greens").generate_from_frequencies(
        positive
    ).to_image()
    axes[0].imshow(
        WordCloud(width=700, height=400, background_color="white", colormap="Greens").generate_from_frequencies(
            positive
        ),
        interpolation="bilinear",
    )
    axes[0].set_title("Pozitīvās atsauksmes — vārdu mākonis")
    axes[0].axis("off")
    axes[1].imshow(
        WordCloud(width=700, height=400, background_color="white", colormap="Reds").generate_from_frequencies(
            negative
        ),
        interpolation="bilinear",
    )
    axes[1].set_title("Negatīvās atsauksmes — vārdu mākonis")
    axes[1].axis("off")
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "6_wordclouds.png", dpi=140)
    plt.close(fig)


def plot_length_effect(raw_texts, labels, predictions) -> None:
    import matplotlib.pyplot as plt

    lengths = np.asarray([len(text.split()) for text in raw_texts])
    edges = [0, 100, 150, 200, 300, 500, 800, np.inf]
    bucket_names = ["<100", "100–149", "150–199", "200–299", "300–499", "500–799", "800+"]
    bucket_ids = np.digitize(lengths, edges[1:-1])
    accuracies = []
    positive_shares = []
    counts = []
    for bucket in range(len(bucket_names)):
        mask = bucket_ids == bucket
        counts.append(int(mask.sum()))
        accuracies.append(
            float(accuracy_score(labels[mask], predictions[mask])) if mask.any() else np.nan
        )
        positive_shares.append(float(np.mean(labels[mask])) if mask.any() else np.nan)

    fig, axis = plt.subplots(figsize=(10, 5))
    positions = np.arange(len(bucket_names))
    bars = axis.bar(positions, accuracies, color="#3b6fd1", label="Precizitāte")
    axis.plot(
        positions,
        positive_shares,
        "o-",
        color="#2e9d4f",
        label="Pozitīvo atsauksmju īpatsvars",
    )
    axis.bar_label(bars, labels=[f"{value:.3f}" if np.isfinite(value) else "—" for value in accuracies])
    axis.set_xticks(positions, [f"{name}\nn={count}" for name, count in zip(bucket_names, counts)])
    axis.set_ylim(0, 1.05)
    axis.set_ylabel("Vērtība")
    axis.set_xlabel("Atsauksmes garums vārdu skaitā")
    axis.set_title("Atsauksmes garuma ietekme uz precizitāti")
    axis.legend()
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "7_length_effect.png", dpi=140)
    plt.close(fig)


def write_text_xray(model: Pipeline, raw_texts, labels, probabilities, indices) -> None:
    vectorizer = model.named_steps["tfidf"]
    classifier = model.named_steps["classifier"]
    names = vectorizer.get_feature_names_out()
    weights = {
        str(word): float(classifier.coef_[0][index])
        for word, index in vectorizer.vocabulary_.items()
        if " " not in str(word)
    }
    scale = float(np.percentile(np.abs(list(weights.values())), 99)) or 1.0
    token_pattern = re.compile(r"\b[\w''-]+\b")

    def highlighted_word(word: str) -> str:
        weight = weights.get(word.lower(), 0.0)
        opacity = min(abs(weight) / scale, 1.0) * 0.85
        color = "46,157,79" if weight > 0 else "209,69,59"
        return (
            f'<span style="background:rgba({color},{opacity:.2f})" '
            f'title="{weight:+.3f}">{html.escape(word)}</span>'
        )

    blocks = []
    for index in indices:
        text = html.unescape(str(raw_texts[index]))
        text = HTML_TAG.sub(" ", text)
        pieces = []
        previous = 0
        for match in token_pattern.finditer(text):
            pieces.append(html.escape(text[previous:match.start()]))
            pieces.append(highlighted_word(match.group()))
            previous = match.end()
        pieces.append(html.escape(text[previous:]))
        prediction = int(probabilities[index] >= 0.5)
        status = "pareizi" if prediction == labels[index] else "KĻŪDA"
        blocks.append(
            "<section>"
            f"<h2>Testa ieraksts #{index} — patiesā: {CLASS_NAMES[int(labels[index])]}, "
            f"prognoze: {CLASS_NAMES[prediction]} ({probabilities[index]:.3f}, {status})</h2>"
            f"<p>{''.join(pieces)}</p>"
            "</section>"
        )

    page = """<!DOCTYPE html>
<html lang="lv">
<head>
<meta charset="utf-8">
<title>IMDB teksta rentgens</title>
<style>
body { font-family: system-ui, sans-serif; max-width: 900px; margin: 2em auto; line-height: 1.7; }
section { margin-bottom: 2.5em; }
h2 { font-size: 1rem; }
span { border-radius: 3px; padding: 0 2px; }
legend { margin-bottom: 1.5em; }
</style>
</head>
<body>
<h1>Teksta “rentgens”</h1>
<legend><span style="background:rgba(46,157,79,0.35)">Zaļš — pozitīvs vārda svars</span>
<span style="background:rgba(209,69,59,0.35)">Sarkans — negatīvs vārda svars</span></legend>
""" + "".join(blocks) + "</body></html>"
    (REPORT_DIR / "8_text_xray.html").write_text(page, encoding="utf-8")


def train_final_model():
    train_texts, train_labels, _, _ = get_imdb_data()
    cleaned_train = [clean_text(text) for text in train_texts]
    best_c = choose_regularization(cleaned_train, train_labels)
    model = make_model(
        make_logistic_regression(best_c),
        **FINAL_VECTOR_PARAMS,
    )
    model.fit(cleaned_train, train_labels)
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="IMDB sentimenta klasifikators")
    parser.add_argument("--interactive", action="store_true", help="pārbauda ievadītu atsauksmi")
    parser.add_argument("--show", action="store_true", help="parāda grafikus")
    args = parser.parse_args()
    if not args.show:
        matplotlib.use("Agg")

    if args.interactive:
        import joblib

        model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else train_final_model()
        if not MODEL_PATH.exists():
            joblib.dump(model, MODEL_PATH)
        interactive_check(model)
        return

    train_raw, train_labels, test_raw, test_labels = get_imdb_data()
    show_random_samples(train_raw, train_labels)
    train_x = [clean_text(text) for text in train_raw]
    test_x = [clean_text(text) for text in test_raw]
    labels = np.asarray(test_labels)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    print("\n=== Bāzes modelis un eksperimenti ===")
    results, model = run_experiments(train_x, train_labels, test_x, test_labels)

    import joblib

    joblib.dump(model, MODEL_PATH)
    save_experiment_report(results)
    probabilities = model.predict_proba(test_x)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    worst = explain_errors(model, test_raw, labels, probabilities)
    plot_top_words(model)
    plot_confusion(labels, predictions)
    plot_experiments(results)
    plot_confidence(labels, probabilities)
    plot_roc_pr(labels, probabilities)
    plot_wordclouds(model)
    plot_length_effect(test_raw, labels, predictions)
    rng = random.Random(RANDOM_STATE)
    correct_indices = [
        index
        for index in range(len(test_raw))
        if predictions[index] == labels[index] and len(test_raw[index].split()) < 160
    ]
    selected_indices = rng.sample(correct_indices, min(3, len(correct_indices)))
    selected_indices.extend(worst[:2].tolist())
    write_text_xray(model, test_raw, labels, probabilities, selected_indices)
    if args.show:
        import matplotlib.pyplot as plt

        plt.show()
    print(
        f"\nUzlabotais modelis: accuracy={accuracy_score(labels, predictions):.4f}, "
        f"F1={f1_score(labels, predictions):.4f}."
    )
    print(f"Atskaite: {REPORT_DIR}")
    print("Interaktīvais režīms: python sentiment.py --interactive")


if __name__ == "__main__":
    main()
