import json
from pathlib import Path
import tempfile
import unittest
import joblib
import numpy as np
from scipy.special import expit
from core import build_pipeline, clean_text, explain, predict_review
from reports import highlighted

TEXTS = ["I loved this wonderful film", "A brilliant beautiful movie", "Great acting and excellent story",
         "Wonderful excellent performances", "I hated this awful film", "A terrible boring movie",
         "Bad acting and dreadful story", "Awful terrible performances"]
LABELS = [1, 1, 1, 1, 0, 0, 0, 0]


class ModelTests(unittest.TestCase):
    def make_model(self, algorithm="nblr"):
        return build_pipeline(dict(grams=(1, 2), features=100, min_df=1, stop=None, model=algorithm)).fit(TEXTS, LABELS)

    def test_cleaning_preserves_negation(self):
        self.assertEqual(clean_text(" <b>NOT</b> good<br /> &amp; NOT bad!\n"), "not good & not bad!")
        self.assertIn("don't", clean_text("DON'T recommend"))

    def test_probabilities_and_signal(self):
        for algorithm in ("lr", "nb", "nblr"):
            with self.subTest(algorithm=algorithm):
                pipeline = self.make_model(algorithm)
                probabilities = pipeline.predict_proba(TEXTS)
                np.testing.assert_allclose(probabilities.sum(axis=1), 1)
                self.assertEqual(predict_review(pipeline, TEXTS[0])["label"], 1)
                self.assertEqual(predict_review(pipeline, TEXTS[4])["label"], 0)

    def test_explanation_reconstructs_probability(self):
        for algorithm in ("lr", "nb", "nblr"):
            pipeline = self.make_model(algorithm)
            classifier = pipeline.named_steps["classifier"]
            bias = (classifier.class_log_prior_[1] - classifier.class_log_prior_[0]
                    if algorithm == "nb" else classifier.intercept_[0])
            log_odds = bias + sum(value for _, value in explain(pipeline, TEXTS[0], limit=10000))
            self.assertAlmostEqual(expit(log_odds), pipeline.predict_proba([TEXTS[0]])[0, 1], places=10)

    def test_no_vocabulary_leakage(self):
        pipeline = self.make_model()
        pipeline.predict_proba(["heldoutuniquetoken wonderful"])
        self.assertNotIn("heldoutuniquetoken", pipeline.named_steps["tfidf"].vocabulary_)

    def test_empty_unknown_and_oversized_input(self):
        pipeline = self.make_model()
        for text in ("", "<br> \n", "zzqqxxx", "a" * 100001):
            with self.subTest(text=text[:15]):
                with self.assertRaises(ValueError):
                    predict_review(pipeline, text)

    def test_html_is_escaped(self):
        rendered = highlighted(self.make_model(), '&lt;script&gt;alert(1)&lt;/script&gt; wonderful')
        self.assertNotIn("<script>", rendered)
        self.assertIn("&lt;script&gt;", rendered)

    def test_serialization_round_trip(self):
        pipeline = self.make_model()
        root = Path(__file__).resolve().parents[1] / ".cache"
        root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as temp:
            path = Path(temp) / "model.joblib"
            joblib.dump(pipeline, path)
            np.testing.assert_allclose(joblib.load(path).predict_proba(TEXTS), pipeline.predict_proba(TEXTS))


class FullRunTests(unittest.TestCase):
    def test_completed_full_run_when_available(self):
        out = Path(__file__).resolve().parents[1] / "artifacts/full"
        if not (out / "metrics.json").exists():
            self.skipTest("Run train.py for full integration checks")
        metrics = json.loads((out / "metrics.json").read_text())
        self.assertEqual(metrics["train_size"], 25000)
        self.assertEqual(metrics["test_size"], 25000)
        self.assertEqual(metrics["validation_size"], 5000)
        results = json.loads((out / "experiments.json").read_text())
        self.assertEqual(len(results), 7)
        self.assertEqual(metrics["selected"]["f1"], max(row["f1"] for row in results))
        self.assertEqual(len(json.loads((out / "errors.json").read_text())), 3)
        for name in ("feature_importance", "confusion_matrix", "experiments", "confidence", "curves", "calibration", "review_length"):
            for suffix in (".svg", ".png"):
                self.assertGreater((out / (name + suffix)).stat().st_size, 1000)
        self.assertIn("Three most confident mistakes", (out / "report.html").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
