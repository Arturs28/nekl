"""Console sentiment prediction. Run after train.py."""
import argparse
from pathlib import Path
import joblib
from core import predict_review

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", nargs="?", help="Review to classify; omit for an interactive console")
    args = parser.parse_args()
    path = ROOT / "artifacts/full/model.joblib"
    if not path.exists():
        parser.exit(1, "No trained model. Run python train.py first.\n")
    pipeline = joblib.load(path)

    def show(text):
        try:
            result = predict_review(pipeline, text)
            print(f'{"POSITIVE (1)" if result["label"] else "NEGATIVE (0)"} · confidence {result["confidence"]:.1%} · P(positive) {result["probability"]:.3f}')
            print("Strongest contributions: " + ", ".join(f"{word}: {value:+.3f}" for word, value in result["features"][:8]))
        except ValueError as exc:
            print(exc)

    if args.text is not None:
        show(args.text)
    else:
        print("IMDB sentiment lab · Enter an English movie review. Type /quit to exit.")
        print("Confidence is an uncalibrated model estimate, not a guarantee.")
        while True:
            try:
                text = input("\nReview > ")
            except (EOFError, KeyboardInterrupt):
                break
            if text.strip().lower() == "/quit":
                break
            show(text)


if __name__ == "__main__":
    main()
