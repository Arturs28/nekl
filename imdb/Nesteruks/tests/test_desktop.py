"""Exercise real native controls and a complete isolated custom-data lesson."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
import pandas as pd

try:
    from PySide6.QtWidgets import QApplication
    from desktop import Studio, configure_app
    QT_AVAILABLE = True
except ImportError:
    QT_AVAILABLE = False

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(QT_AVAILABLE, "Desktop checks require PySide6")
class DesktopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        configure_app(cls.app)

    def setUp(self):
        self.state = ROOT / ".cache/desktop_state.json"
        self.old_state = self.state.read_bytes() if self.state.exists() else None
        self.window = Studio()
        self.window.model_dir = ROOT / "artifacts/full"
        self.window.show()
        self.app.processEvents()
        self.temp = tempfile.TemporaryDirectory(dir=ROOT / ".cache")

    def tearDown(self):
        self.wait_for(lambda: not self.window.jobs)
        if self.window.process:
            self.window.stop_training()
            self.wait_for(lambda: self.window.process is None)
        self.window.close()
        self.app.processEvents()
        if self.old_state is None:
            self.state.unlink(missing_ok=True)
        else:
            self.state.write_bytes(self.old_state)
        self.temp.cleanup()

    def wait_for(self, condition, timeout=60):
        deadline = time.monotonic() + timeout
        while not condition() and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(.015)
        self.app.processEvents()
        self.assertTrue(condition(), "Desktop action did not finish in time")

    def test_native_predictions_and_input_errors(self):
        if not (ROOT / "artifacts/full/model.joblib").exists():
            self.skipTest("Train the original model first")
        for text, expected in [("An excellent wonderful film. I loved it.", "you liked it"),
                               ("A terrible boring awful movie. I hated it.", "you didn't like it")]:
            self.window.review.setPlainText(text)
            self.window.analyze_button.click()
            self.wait_for(lambda: "review" not in self.window.jobs)
            self.assertIn(expected, self.window.verdict.text())
            self.assertIsNotNone(self.window.ring.value)
        self.window.review.setPlainText("")
        self.assertIsNone(self.window.ring.value)
        self.window.analyze_button.click()
        self.assertIn("First, type", self.window.review_message.text())
        self.window.review.setPlainText("zzqxxyyzzq")
        self.window.analyze_button.click()
        self.wait_for(lambda: "review" not in self.window.jobs)
        self.assertIn("No known words", self.window.review_message.text())
        for i in range(5):
            self.window.navigation.button(i).click()
            self.assertEqual(self.window.stack.currentIndex(), i)

    def test_file_predictions_handle_unknown_words(self):
        if not (ROOT / "artifacts/full/model.joblib").exists():
            self.skipTest("Train the original model first")
        path = Path(self.temp.name) / "batch.csv"
        pd.DataFrame({"text": ["A wonderful excellent film", "A terrible awful film", "zzxqqxxzz"]}).to_csv(path, index=False)
        with patch("desktop.QFileDialog.getOpenFileName", return_value=(str(path), "")):
            self.window.import_batch()
        self.wait_for(lambda: "batch" not in self.window.jobs)
        self.assertEqual(len(self.window.batch_frame), 3)
        self.assertEqual(self.window.batch_frame.iloc[0].prediction, "Liked it")
        self.assertEqual(self.window.batch_frame.iloc[1].prediction, "Didn't like it")
        self.assertTrue(pd.isna(self.window.batch_frame.iloc[2].confidence))

    def test_custom_upload_training_adoption_and_restore(self):
        path = Path(self.temp.name) / "lesson.csv"
        pd.DataFrame({"text": [f"A wonderful excellent film. I loved this story number {i}." for i in range(60)] +
            [f"A terrible awful film. I hated this boring story number {i}." for i in range(60)],
            "label": [1]*60 + [0]*60}).to_csv(path, index=False)
        original_model = ROOT / "artifacts/full/model.joblib"
        original_time = original_model.stat().st_mtime_ns if original_model.exists() else None
        with patch("desktop.QFileDialog.getOpenFileName", return_value=(str(path), "")):
            self.window.upload_training()
        self.wait_for(lambda: "upload" not in self.window.jobs)
        self.assertIsNotNone(self.window.training_upload)
        self.assertEqual(self.window.source.currentIndex(), 1)
        self.window.teach_button.click()
        self.wait_for(lambda: self.window.process is None, timeout=120)
        self.assertTrue(self.window.use_new.isEnabled(), self.window.train_status.text())
        self.window.use_new.click()
        self.assertEqual(self.window.model_dir, self.window.pending_output)
        self.assertEqual(self.window.metrics_labels[1].text(), "24")
        self.assertFalse(self.window.chart.pixmap.isNull())
        self.assertEqual(self.window.experiment_table.rowCount(), 7)
        if original_time is not None:
            self.assertEqual(original_model.stat().st_mtime_ns, original_time)
            self.window.use_original.click()
            self.assertEqual(self.window.model_dir, ROOT / "artifacts/full")
