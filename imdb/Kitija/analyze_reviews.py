"""Analizē lietotāja ierakstītas vai failā iedotas atsauksmes ar saglabāto IMDB modeli.

Piemēri:
    python analyze_reviews.py
    python analyze_reviews.py --text "This movie was brilliant!"
    python analyze_reviews.py --file reviews.txt
"""

from __future__ import annotations

import argparse
import html
import re
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


HERE = Path(__file__).resolve().parent
MODEL_FILE = HERE / "model.joblib"


def clean_text(text: str) -> str:
    text = html.unescape(str(text))
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.lower().strip()


def analyze(model, text: str, number: int | None = None) -> dict | None:
    cleaned = clean_text(text)
    if not cleaned:
        print("Kļūda: atsauksme ir tukša.")
        return None

    probabilities = model.predict_proba([cleaned])[0]
    prediction = int(probabilities.argmax())
    label = "Pozitīva (1)" if prediction == 1 else "Negatīva (0)"

    prefix = f"\n=== Atsauksme {number} ===\n" if number is not None else ""
    print(prefix + f"Teksts: {text.strip()}")
    print(f"Prognoze: {label}")
    print(f"Pārliecība: {probabilities[prediction]:.1%}")
    print(f"Negatīva iespējamība: {probabilities[0]:.1%}")
    print(f"Pozitīva iespējamība: {probabilities[1]:.1%}")
    return {
        "text": text.strip(),
        "prediction": prediction,
        "label": label,
        "negative": float(probabilities[0]),
        "positive": float(probabilities[1]),
        "confidence": float(probabilities[prediction]),
    }


def write_graph(results: list[dict]) -> Path:
    report_dir = HERE / "report"
    report_dir.mkdir(exist_ok=True)
    chart_path = report_dir / "analyzed_reviews_probabilities.png"
    names = [f"Atsauksme {i}" for i in range(1, len(results) + 1)]
    negative = [result["negative"] for result in results]
    positive = [result["positive"] for result in results]

    fig, ax = plt.subplots(figsize=(9, max(3.5, 0.55 * len(results))))
    y = range(len(results))
    ax.barh(y, negative, color="#d64545", label="Negatīva")
    ax.barh(y, positive, left=negative, color="#2d9b57", alpha=0.85, label="Pozitīva")
    ax.set_yticks(list(y), names)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Klases iespējamība")
    ax.set_title("Atsauksmju sentimenta novērtējums")
    ax.legend(loc="lower center", ncol=2)
    fig.tight_layout()
    fig.savefig(chart_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return chart_path


def highlighted_text(model, text: str) -> str:
    vectorizer = model.named_steps["tfidf"]
    coefficients = model.named_steps["clf"].coef_[0]
    vocabulary = vectorizer.vocabulary_
    scale = max(abs(float(value)) for value in coefficients)
    parts = []
    last = 0
    for match in re.finditer(r"\w+", text):
        parts.append(html.escape(text[last:match.start()]))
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
        parts.append(
            f'<span title="{weight:+.3f}" style="background:{background};padding:1px">'
            f"{html.escape(word)}</span>"
        )
        last = match.end()
    parts.append(html.escape(text[last:]))
    return "".join(parts)


def write_html_report(model, results: list[dict]) -> Path:
    report_dir = HERE / "report"
    chart_path = write_graph(results)
    cards = []
    for number, result in enumerate(results, 1):
        cards.append(
            "<article>"
            f"<h2>Atsauksme {number}: {html.escape(result['label'])}</h2>"
            f"<p>{highlighted_text(model, result['text'])}</p>"
            "<div class='probabilities'>"
            f"<div><span>Negatīva</span><div class='track'><i class='negative' "
            f"style='width:{result['negative'] * 100:.1f}%'></i></div>"
            f"<b>{result['negative']:.1%}</b></div>"
            f"<div><span>Pozitīva</span><div class='track'><i class='positive' "
            f"style='width:{result['positive'] * 100:.1f}%'></i></div>"
            f"<b>{result['positive']:.1%}</b></div></div>"
            "</article>"
        )
    page = f"""<!doctype html>
<html lang="lv"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Atsauksmju analīzes atskaite</title>
<style>body{{font-family:Arial,sans-serif;background:#f4f6f8;margin:0;color:#20242a}}
main{{max-width:1000px;margin:auto;padding:24px}}h1{{color:#183b65}}
section,article{{background:white;border-radius:8px;padding:18px;margin:16px 0;
box-shadow:0 2px 8px #0002}}article p{{line-height:2}}article span{{border-radius:3px}}
section img{{max-width:100%;height:auto}}.probabilities>div{{display:grid;
grid-template-columns:90px 1fr 55px;gap:10px;align-items:center;margin:8px 0}}
.track{{height:16px;background:#ddd;border-radius:8px;overflow:hidden}}
.track i{{display:block;height:100%}}.negative{{background:#d64545}}.positive{{background:#2d9b57}}
</style></head><body><main><h1>Atsauksmju analīzes atskaite</h1>
<section><h2>Grafiskais salīdzinājums</h2>
<img src="{chart_path.name}" alt="Atsauksmju klases iespējamības"></section>
{"".join(cards)}<section><p>Teksta rentgenā zaļš apzīmē pozitīvu ietekmi,
sarkans — negatīvu ietekmi. Tumšāks tonis norāda lielāku vārda svaru.</p></section>
</main></body></html>"""
    report_path = report_dir / "analyzed_reviews.html"
    report_path.write_text(page, encoding="utf-8")
    return report_path


def finish_report(model, results: list[dict]) -> None:
    if not results:
        print("Nav analizējamu atsauksmju.")
        return
    report_path = write_html_report(model, results)
    print(f"\nGrafiskā vizualizācija: {report_path}")


def interactive(model) -> list[dict]:
    print("Ievadi filmas atsauksmi angļu valodā.")
    print("Tukša rinda aizver programmu.\n")
    results = []
    number = 1
    while True:
        try:
            text = input("Atsauksme> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            break
        result = analyze(model, text, number)
        if result is not None:
            results.append(result)
            number += 1
        print()
    finish_report(model, results)
    return results


def analyze_file(model, path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(f"Fails nav atrasts: {path}")

    reviews = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()
               if line.strip()]
    if not reviews:
        print("Fails nesatur atsauksmes.")
        return []

    results = []
    for number, review in enumerate(reviews, 1):
        result = analyze(model, review, number)
        if result is not None:
            results.append(result)
    finish_report(model, results)
    return results


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Analizē IMDB atsauksmes")
    parser.add_argument("--text", help="viena atsauksme komandrindas argumentā")
    parser.add_argument("--file", help="teksta fails; katra aizpildītā rinda ir atsauksme")
    args = parser.parse_args()

    if not MODEL_FILE.is_file():
        raise SystemExit(
            f"Nav atrasts modelis: {MODEL_FILE}. Vispirms palaid sentiment.py "
            "bez --interactive, lai izveidotu model.joblib."
        )

    model = joblib.load(MODEL_FILE)
    if args.text is not None:
        result = analyze(model, args.text)
        finish_report(model, [result] if result is not None else [])
    elif args.file is not None:
        analyze_file(model, Path(args.file))
    else:
        interactive(model)


if __name__ == "__main__":
    main()
