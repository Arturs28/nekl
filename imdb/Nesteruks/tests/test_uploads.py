from pathlib import Path
import tempfile
import unittest
import pandas as pd
from desktop_data import read_reviews, custom_splits

ROOT = Path(__file__).resolve().parents[1]


class UploadTests(unittest.TestCase):
    def setUp(self):
        (ROOT / ".cache").mkdir(exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=ROOT / ".cache")
        self.path = Path(self.temp.name) / "reviews.csv"

    def tearDown(self):
        self.temp.cleanup()

    def sample(self):
        return pd.DataFrame({"text": [f"A wonderful excellent film. I loved this story number {i}." for i in range(60)] +
            [f"A terrible awful film. I hated this boring story number {i}." for i in range(60)], "label": [1]*60 + [0]*60})

    def test_stratified_custom_exam_has_no_duplicate_reviews(self):
        self.sample().to_csv(self.path, index=False)
        train, test = custom_splits(self.path)
        self.assertEqual(len(train), 96)
        self.assertEqual(len(test), 24)
        self.assertEqual(set(train.text) & set(test.text), set())
        self.assertEqual(set(test.label), {0, 1})

    def test_conflicting_answers_are_rejected(self):
        frame = self.sample()
        frame.loc[60, "text"] = frame.loc[0, "text"]
        frame.to_csv(self.path, index=False)
        with self.assertRaisesRegex(ValueError, "different labels"):
            read_reviews(self.path, labeled=True)

    def test_missing_labels_or_too_few_examples_are_rejected(self):
        pd.DataFrame({"text": ["A nice film"]}).to_csv(self.path, index=False)
        with self.assertRaisesRegex(ValueError, "label column"):
            read_reviews(self.path, labeled=True)
        self.sample().head(30).to_csv(self.path, index=False)
        with self.assertRaisesRegex(ValueError, "100 different reviews"):
            read_reviews(self.path, labeled=True)

    def test_text_upload_and_unknown_columns(self):
        txt = self.path.with_suffix(".txt")
        txt.write_text("A good film\n\nA bad film\n", encoding="utf-8")
        self.assertEqual(len(read_reviews(txt)), 2)
        pd.DataFrame({"wrong_name": ["hello"]}).to_csv(self.path, index=False)
        with self.assertRaisesRegex(ValueError, "column called text"):
            read_reviews(self.path)

    def test_blank_review_is_rejected(self):
        pd.DataFrame({"text": ["<br>  "]}).to_csv(self.path, index=False)
        with self.assertRaisesRegex(ValueError, "Each row"):
            read_reviews(self.path)
