"""Review Studio: a native, local Python desktop app. Run with run.cmd."""
import json
import os
from pathlib import Path
import re
import shutil
import sys
from datetime import datetime

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
os.environ.setdefault("HF_HOME", str(ROOT / ".cache/huggingface"))

from PySide6.QtCore import Qt, QObject, QRunnable, QThreadPool, Signal, Slot, QProcess, QProcessEnvironment, QRectF
from PySide6.QtGui import QColor, QFont, QFontDatabase, QPainter, QPalette, QPen, QPixmap, QShortcut, QKeySequence
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QFrame, QLabel, QPushButton,
    QVBoxLayout, QHBoxLayout, QGridLayout, QStackedWidget, QScrollArea, QPlainTextEdit,
    QComboBox, QProgressBar, QFileDialog, QMessageBox, QTableWidget, QTableWidgetItem,
    QHeaderView, QAbstractItemView, QButtonGroup, QLayout)

STYLE = """
QWidget { font-family: 'Segoe UI', 'Helvetica Neue', sans-serif; font-size: 14px; color: #24252b; }
QMainWindow, QWidget#Main { background: #f7f8fa; }
QFrame#Sidebar { background: #edeef2; border-right: 1px solid #dedfe6; }
QFrame#Card { background: white; border: 1px solid #e5e6ed; border-radius: 18px; }
QLabel { background: transparent; }
QLabel#Title { font-size: 34px; font-weight: 700; letter-spacing: -1px; }
QLabel#Heading { font-size: 19px; font-weight: 650; }
QLabel#Muted { color: #777a89; font-size: 13px; }
QLabel#Eyebrow { color: #7d8190; font-size: 11px; font-weight: 650; letter-spacing: 1px; }
QLabel#Metric { font-size: 26px; font-weight: 700; }
QPushButton { background: white; border: 1px solid #dedfe7; border-radius: 9px; padding: 10px 16px; }
QPushButton:hover { background: #f1f3f8; border-color: #b6bfd5; }
QPushButton:pressed { background: #e6eaf4; }
QPushButton:disabled { color: #a4a7b3; background: #f1f2f5; border-color: #e7e8ee; }
QPushButton#Primary { background: #3478f6; color: white; border: none; font-weight: 650; padding: 13px 22px; }
QPushButton#Primary:hover { background: #2265df; }
QPushButton#Primary:disabled { background: #b7cafa; color: #f7f9ff; }
QPushButton#Nav { text-align: left; background: transparent; border: none; padding: 13px 17px; color: #626575; }
QPushButton#Nav:hover { background: #e3e5ed; }
QPushButton#Nav:checked { background: #dce7fe; color: #2464d1; font-weight: 650; }
QPlainTextEdit { background: #fafbfe; border: 1px solid #dfe3ed; border-radius: 12px; padding: 14px; selection-background-color: #cfe0ff; font-size: 16px; }
QPlainTextEdit:focus { border: 1px solid #78a7ff; }
QComboBox { background: white; border: 1px solid #dedfe7; border-radius: 9px; padding: 10px; min-height: 20px; }
QComboBox QAbstractItemView { background: white; selection-background-color: #dce7fe; }
QProgressBar { background: #eef0f5; border: none; border-radius: 4px; min-height: 8px; max-height: 8px; }
QProgressBar::chunk { background: #3478f6; border-radius: 4px; }
QTableWidget { background: white; border: 1px solid #e5e6ed; border-radius: 12px; gridline-color: #eef0f5; selection-background-color: #e6efff; selection-color: #24252b; }
QHeaderView::section { background: #f4f6fa; border: none; padding: 12px 8px; font-weight: 650; color: #727686; }
QScrollArea { background: transparent; border: none; }
QScrollBar:vertical { width: 9px; background: transparent; }
QScrollBar::handle:vertical { background: #cdd1dc; border-radius: 4px; min-height: 24px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0px; }
"""


def label(text, kind=None):
    widget = QLabel(text)
    widget.setTextFormat(Qt.TextFormat.PlainText)
    widget.setWordWrap(True)
    if kind:
        widget.setObjectName(kind)
    return widget


def button(text, callback, primary=False):
    widget = QPushButton(text)
    widget.setCursor(Qt.CursorShape.PointingHandCursor)
    if primary:
        widget.setObjectName("Primary")
    widget.clicked.connect(callback)
    return widget


def card():
    widget = QFrame()
    widget.setObjectName("Card")
    layout = QVBoxLayout(widget)
    layout.setContentsMargins(24, 24, 24, 24)
    layout.setSpacing(14)
    layout.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)
    return widget, layout


def read_json(folder, name, default):
    try:
        return json.loads((folder / name).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


class WorkerSignals(QObject):
    completed = Signal(str, object, str)


class Worker(QRunnable):
    def __init__(self, kind, work):
        super().__init__()
        self.kind, self.work = kind, work
        self.signals = WorkerSignals()

    def run(self):
        try:
            self.signals.completed.emit(self.kind, self.work(), "")
        except Exception as exc:
            self.signals.completed.emit(self.kind, None, str(exc))


class ConfidenceRing(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumSize(190, 160)
        self.value = None
        self.color = QColor("#3478f6")

    def set_result(self, value=None, positive=True):
        self.value = value
        self.color = QColor("#229b79" if positive else "#db6874")
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        diameter = min(self.width() - 24, self.height() - 24, 170)
        rect = QRectF((self.width() - diameter) / 2, (self.height() - diameter) / 2, diameter, diameter)
        painter.setPen(QPen(QColor("#edf0f6"), 10))
        painter.drawEllipse(rect)
        if self.value is not None:
            painter.setPen(QPen(self.color, 10, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.drawArc(rect, 90 * 16, -int(self.value * 360 * 16))
        painter.setPen(QColor("#252733"))
        font = QFont("Segoe UI", 27)
        font.setBold(True)
        painter.setFont(font)
        painter.drawText(rect.adjusted(0, -8, 0, -8), Qt.AlignmentFlag.AlignCenter,
                         f"{min(self.value, .999):.1%}" if self.value is not None else "—")
        painter.setFont(QFont("Segoe UI", 10))
        painter.setPen(QColor("#838696"))
        painter.drawText(rect.adjusted(0, 62, 0, 0), Qt.AlignmentFlag.AlignCenter, "confidence" if self.value is not None else "ready to read")


class Chart(QWidget):
    def __init__(self):
        super().__init__()
        self.pixmap = QPixmap()
        self.setMinimumHeight(300)

    def set_image(self, path):
        self.pixmap = QPixmap(str(path))
        self.updateGeometry()
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        if self.pixmap.isNull():
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "A chart will appear after teaching the model.")
            return
        scaled = self.pixmap.scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        painter.drawPixmap((self.width() - scaled.width()) // 2, (self.height() - scaled.height()) // 2, scaled)


class Studio(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Review Studio · Nesteruks")
        self.resize(1240, 880)
        self.setMinimumSize(1020, 740)
        self.pool = QThreadPool(self)
        self.jobs = {}
        self.batch_frame = None
        self.training_upload = None
        self.training_output = None
        self.pending_output = None
        self.process = None
        self.training_log = ""
        self.lesson_stopped = False
        self.model_dir = ROOT / "artifacts/full"
        state = read_json(ROOT / ".cache", "desktop_state.json", {})
        candidate = (ROOT / state.get("model", "artifacts/full")).resolve()
        if candidate.is_relative_to(ROOT / "artifacts") and (candidate / "model.joblib").exists():
            self.model_dir = candidate
        shell = QWidget()
        shell.setObjectName("Main")
        self.setCentralWidget(shell)
        layout = QHBoxLayout(shell)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        sidebar = QFrame()
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(205)
        nav = QVBoxLayout(sidebar)
        nav.setContentsMargins(18, 30, 18, 24)
        nav.setSpacing(8)
        logo = label("N", "Metric")
        logo.setAlignment(Qt.AlignmentFlag.AlignCenter)
        logo.setFixedSize(44, 44)
        logo.setStyleSheet("background: #3478f6; color: white; border-radius: 13px;")
        nav.addWidget(logo)
        nav.addSpacing(8)
        nav.addWidget(label("Review Studio", "Heading"))
        nav.addWidget(label("BY NESTERUKS", "Eyebrow"))
        nav.addSpacing(30)
        self.stack = QStackedWidget()
        self.navigation = QButtonGroup(self)
        for index, text in enumerate(["Test a review", "Check a file", "Teach the model", "See the results", "How it works"]):
            control = QPushButton(text)
            control.setObjectName("Nav")
            control.setCheckable(True)
            control.setCursor(Qt.CursorShape.PointingHandCursor)
            self.navigation.addButton(control, index)
            nav.addWidget(control)
        self.navigation.idClicked.connect(self.stack.setCurrentIndex)
        self.navigation.button(0).setChecked(True)
        nav.addStretch()
        nav.addWidget(label("PRIVATE BY DESIGN", "Eyebrow"))
        nav.addWidget(label("Your reviews stay\non this computer.", "Muted"))
        nav.addSpacing(16)
        self.model_caption = label("", "Muted")
        nav.addWidget(self.model_caption)
        layout.addWidget(sidebar)
        layout.addWidget(self.stack, 1)
        self.build_review()
        self.build_batch()
        self.build_teach()
        self.build_results()
        self.build_learn()
        self.load_results()
        self.statusBar().showMessage("Ready. Start with one review, or choose an example.")
        QShortcut(QKeySequence("Ctrl+Return"), self, activated=self.analyze)

    def page(self, eyebrow, title, description):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        body = QWidget()
        body.setObjectName("Main")
        layout = QVBoxLayout(body)
        layout.setContentsMargins(36, 32, 36, 30)
        layout.setSpacing(19)
        layout.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)
        layout.addWidget(label(eyebrow.upper(), "Eyebrow"))
        layout.addWidget(label(title, "Title"))
        layout.addWidget(label(description, "Muted"))
        scroll.setWidget(body)
        self.stack.addWidget(scroll)
        return layout

    def build_review(self):
        layout = self.page("Your little movie helper", "What did you think?", "Write about a movie. The model will guess whether you liked it.")
        row = QHBoxLayout()
        editor_card, editor_layout = card()
        editor_layout.addWidget(label("Your movie review", "Heading"))
        self.review = QPlainTextEdit()
        self.review.setPlaceholderText("The acting was wonderful, and I loved the ending…")
        self.review.setMinimumHeight(210)
        self.review.setAccessibleName("English movie review")
        self.review.textChanged.connect(self.review_changed)
        editor_layout.addWidget(self.review)
        examples = QHBoxLayout()
        examples.addWidget(label("Try one:", "Muted"))
        examples.addWidget(button("Liked it", lambda: self.review.setPlainText("The acting was wonderful and the story was beautiful. I loved this movie and would happily watch it again.")))
        examples.addWidget(button("Didn't like it", lambda: self.review.setPlainText("A terrible, boring movie. The acting was awful and the plot was pointless. A complete waste of time.")))
        examples.addStretch()
        editor_layout.addLayout(examples)
        self.analyze_button = button("Read my review  →", self.analyze, True)
        editor_layout.addWidget(self.analyze_button)
        self.review_message = label("English reviews work best. Press Ctrl + Enter to analyze.", "Muted")
        editor_layout.addWidget(self.review_message)
        row.addWidget(editor_card, 3)
        result_card, result_layout = card()
        result_layout.addWidget(label("THE MODEL'S GUESS", "Eyebrow"))
        self.verdict = label("Let's find out.", "Heading")
        result_layout.addWidget(self.verdict)
        self.ring = ConfidenceRing()
        result_layout.addWidget(self.ring)
        self.verdict_detail = label("Your result will appear here.", "Muted")
        result_layout.addWidget(self.verdict_detail)
        result_layout.addStretch()
        result_layout.addWidget(label("Even a confident guess can be wrong. The model has no “neutral” answer.", "Muted"))
        row.addWidget(result_card, 2)
        layout.addLayout(row)
        signals_card, self.signals_layout = card()
        self.signals_layout.addWidget(label("Words that helped it decide", "Heading"))
        self.signals_layout.addWidget(label("After a prediction, see which words and phrases pushed the guess each way.", "Muted"))
        layout.addWidget(signals_card)
        layout.addStretch()

    def review_changed(self):
        if not hasattr(self, "verdict"):
            return
        self.verdict.setText("Let's find out.")
        self.verdict_detail.setText("Read the review to see a fresh result.")
        self.ring.set_result()
        if hasattr(self, "signals_layout"):
            self.clear_signals()

    def clear_signals(self):
        while self.signals_layout.count() > 2:
            item = self.signals_layout.takeAt(2)
            if item.widget():
                item.widget().deleteLater()

    def analyze(self):
        if "review" in self.jobs:
            return
        text = self.review.toPlainText()
        if not text.strip():
            self.review_message.setText("First, type a review or choose one of the examples.")
            return
        if len(text) > 100000:
            self.review_message.setText("That is a very long review. Please use fewer than 100,000 characters.")
            return
        self.analyze_button.setEnabled(False)
        self.review.setReadOnly(True)
        self.review_message.setText("Reading your review…")
        model_path = self.model_dir / "model.joblib"
        def work():
            import joblib
            from core import predict_review
            return text, predict_review(joblib.load(model_path), text)
        self.start_job("review", work)

    def build_batch(self):
        layout = self.page("One file, lots of reviews", "Bring your own reviews.", "Choose a CSV with a text column, or a TXT file with one review on each line.")
        panel, box = card()
        box.addWidget(label("Check a whole file", "Heading"))
        box.addWidget(label("No answers needed. The model will guess “liked it” or “didn't like it” for each review.", "Muted"))
        actions = QHBoxLayout()
        self.batch_button = button("Choose a review file…", self.import_batch, True)
        self.export_button = button("Save the answers…", self.export_batch)
        self.export_button.setEnabled(False)
        actions.addWidget(self.batch_button)
        actions.addWidget(self.export_button)
        actions.addStretch()
        box.addLayout(actions)
        self.batch_message = label("CSV or TXT · Up to 20 MB · Files stay on this computer", "Muted")
        box.addWidget(self.batch_message)
        layout.addWidget(panel)
        self.batch_table = self.table(["Review", "The model's guess", "Confidence"])
        self.batch_table.setMinimumHeight(330)
        layout.addWidget(self.batch_table)

    def import_batch(self):
        path, _ = QFileDialog.getOpenFileName(self, "Choose movie reviews", "", "Reviews (*.csv *.txt)")
        if not path:
            return
        self.batch_button.setEnabled(False)
        self.export_button.setEnabled(False)
        self.batch_message.setText("Reading the file and checking its reviews…")
        model_path = self.model_dir / "model.joblib"
        def work():
            import joblib
            import numpy as np
            from desktop_data import read_reviews
            frame = read_reviews(path)
            pipeline = joblib.load(model_path)
            vectorizer = pipeline.named_steps["tfidf"]
            probabilities, known = [], []
            for start in range(0, len(frame), 256):
                texts = frame.text.iloc[start:start+256].tolist()
                probabilities.extend(pipeline.predict_proba(texts)[:, 1].tolist())
                known.extend((vectorizer.transform(texts).getnnz(axis=1) > 0).tolist())
            probability = np.array(probabilities)
            frame["prediction"] = np.where(known, np.where(probability >= .5, "Liked it", "Didn't like it"), "Unknown words — needs a longer review")
            frame["confidence"] = np.where(known, np.maximum(probability, 1-probability), np.nan)
            frame["probability_positive"] = np.where(known, probability, np.nan)
            return frame
        self.start_job("batch", work)

    def export_batch(self):
        if self.batch_frame is None:
            return
        folder = ROOT / "exports"
        folder.mkdir(exist_ok=True)
        target = folder / datetime.now().strftime("predictions-%Y%m%d-%H%M%S-%f.csv")
        try:
            # Spreadsheet programs must treat user-provided text as text, not formulas.
            safe = self.batch_frame.copy()
            for name in safe.select_dtypes(include="object").columns:
                safe[name] = safe[name].map(lambda v: "'" + v if isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@")) else v)
            safe.to_csv(target, index=False, encoding="utf-8-sig")
            self.batch_message.setText(f"Saved {len(safe):,} answers to Nesteruks/exports/{target.name}")
        except OSError as exc:
            self.batch_message.setText(f"Could not save the file: {exc}")

    def build_teach(self):
        layout = self.page("Practice makes progress", "Teach it something new.", "Give the model examples and their answers. It tries seven ways to learn and keeps the best one.")
        panel, box = card()
        box.addWidget(label("1. Choose its schoolbooks", "Heading"))
        self.source = QComboBox()
        self.source.addItems(["The original 50,000 IMDB reviews", "My own labeled CSV file"])
        box.addWidget(self.source)
        box.addWidget(label("Your CSV needs two columns: text and label. Use 1 for liked it and 0 for didn't like it. Include at least 100 different reviews, with at least 25 of each kind.", "Muted"))
        upload_row = QHBoxLayout()
        self.upload_button = button("Choose teaching examples…", self.upload_training)
        upload_row.addWidget(self.upload_button)
        upload_row.addWidget(button("Save a tiny example CSV", self.save_template))
        box.addLayout(upload_row)
        self.upload_caption = label("The tiny example shows the format; add your own reviews before teaching.", "Muted")
        box.addWidget(self.upload_caption)
        layout.addWidget(panel)
        panel, box = card()
        box.addWidget(label("2. Let it practice", "Heading"))
        box.addWidget(label("We keep some reviews hidden for a fair final exam. Teaching can take a few minutes. More data does not always make the model better.", "Muted"))
        self.teach_button = button("Start learning  →", self.start_training, True)
        box.addWidget(self.teach_button)
        self.train_progress = QProgressBar()
        self.train_progress.setRange(0, 9)
        self.train_progress.setValue(0)
        self.train_progress.setTextVisible(False)
        box.addWidget(self.train_progress)
        self.train_status = label("Ready when you are. Your current model stays available while a new one learns.", "Muted")
        box.addWidget(self.train_status)
        controls = QHBoxLayout()
        self.use_new = button("Use the new model", self.use_new_model)
        self.use_new.setEnabled(False)
        self.use_original = button("Use the original model", self.restore_original)
        self.cancel_training = button("Stop learning", self.stop_training)
        self.cancel_training.setEnabled(False)
        controls.addWidget(self.use_new)
        controls.addWidget(self.use_original)
        controls.addWidget(self.cancel_training)
        box.addLayout(controls)
        layout.addWidget(panel)
        layout.addWidget(label("A custom model is scored on its own hidden reviews. Its score cannot be compared directly with the original IMDB score.", "Muted"))
        layout.addStretch()

    def save_template(self):
        target = ROOT / "exports/teaching-example.csv"
        target.parent.mkdir(exist_ok=True)
        target.write_text('text,label\n"A beautiful film. I loved it.",1\n"The movie was boring and awful.",0\n', encoding="utf-8-sig")
        self.upload_caption.setText("Saved Nesteruks/exports/teaching-example.csv. This is only a format example; add at least 100 real reviews.")

    def upload_training(self):
        path, _ = QFileDialog.getOpenFileName(self, "Choose labeled movie reviews", "", "CSV (*.csv)")
        if not path:
            return
        self.upload_button.setEnabled(False)
        self.teach_button.setEnabled(False)
        self.upload_caption.setText("Checking your teaching examples…")
        def work():
            from desktop_data import store_training_upload
            return store_training_upload(path)
        self.start_job("upload", work)

    def start_training(self):
        if self.process is not None:
            return
        if self.source.currentIndex() == 1 and not self.training_upload:
            self.train_status.setText("First choose a CSV that includes the right answers (text and label columns).")
            return
        run_id = datetime.now().strftime("lesson-%Y%m%d-%H%M%S-%f")
        self.training_output = ROOT / "artifacts/runs" / run_id
        args = ["-u", str(ROOT / "train.py"), "--run-id", run_id]
        if self.source.currentIndex() == 1:
            args += ["--dataset", str(self.training_upload)]
        self.process = QProcess(self)
        self.process.setWorkingDirectory(str(ROOT))
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONUTF8", "1")
        env.insert("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
        self.process.setProcessEnvironment(env)
        self.process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self.process.readyReadStandardOutput.connect(self.training_update)
        self.process.finished.connect(self.training_finished)
        self.process.errorOccurred.connect(self.training_error)
        self.training_log = ""
        self.lesson_stopped = False
        self.train_status.setText("Opening the schoolbooks… Original data may need a first-time internet download.")
        self.teach_button.setEnabled(False)
        self.source.setEnabled(False)
        self.upload_button.setEnabled(False)
        self.cancel_training.setEnabled(True)
        self.use_new.setEnabled(False)
        self.train_progress.setValue(0)
        self.process.start(sys.executable, args)

    def training_update(self):
        if self.process is None:
            return
        self.training_log += bytes(self.process.readAllStandardOutput()).decode("utf-8", errors="replace")
        matches = re.findall(r"Running (\d+)", self.training_log)
        if matches:
            step = int(matches[-1])
            self.train_progress.setValue(step)
            self.train_status.setText(f"Trying learning recipe {step} of 7. You can still test reviews while it learns.")
        if "Selected by validation" in self.training_log:
            self.train_progress.setValue(8)
            self.train_status.setText("Found the best recipe. Taking the final exam and drawing the charts…")

    def training_error(self, error):
        if error == QProcess.ProcessError.FailedToStart:
            self.training_finished(-1, QProcess.ExitStatus.CrashExit)

    def training_finished(self, code, status):
        if self.process is None:
            return
        self.training_update()
        self.process.deleteLater()
        self.process = None
        self.teach_button.setEnabled(True)
        self.source.setEnabled(True)
        self.upload_button.setEnabled(True)
        self.cancel_training.setEnabled(False)
        if code == 0 and (self.training_output / "report.html").exists():
            self.pending_output = self.training_output
            metrics = read_json(self.pending_output, "metrics.json", {})
            score = metrics["test"]["accuracy"]
            self.train_progress.setValue(9)
            self.train_status.setText(f"All done! The new model got {score:.1%} right on its own final exam. Choose “Use the new model” to try it.")
            self.use_new.setEnabled(True)
        else:
            if self.lesson_stopped:
                detail = "You stopped the lesson. You can try again whenever you like."
            elif any(term in self.training_log.lower() for term in ("empty vocabulary", "no terms remain")):
                detail = "These reviews do not share enough useful words. Try more, longer examples with both liked and disliked movies."
            elif any(term in self.training_log.lower() for term in ("urlerror", "connectionerror", "timed out")):
                detail = "The schoolbooks could not download. Check your internet connection and try again."
            else:
                detail = "The lesson could not finish. Check your examples and try again. Technical details are saved with the lesson."
            self.train_status.setText("Your current model is safe. " + detail)
        if self.training_output:
            self.training_output.mkdir(parents=True, exist_ok=True)
            (self.training_output / "training.log").write_text(self.training_log, encoding="utf-8")

    def stop_training(self):
        if self.process:
            self.lesson_stopped = True
            self.process.kill()

    def use_new_model(self):
        if self.pending_output:
            self.select_model(self.pending_output)

    def restore_original(self):
        if not (ROOT / "artifacts/full/model.joblib").exists():
            self.train_status.setText("The original model is not trained yet. Choose the original reviews and start learning.")
            return
        self.select_model(ROOT / "artifacts/full")

    def select_model(self, folder):
        if self.jobs:
            self.train_status.setText("Please wait for the current review or file check to finish, then switch models.")
            return
        self.model_dir = folder
        state = ROOT / ".cache/desktop_state.json"
        state.parent.mkdir(exist_ok=True)
        state.write_text(json.dumps({"model": str(folder.relative_to(ROOT))}), encoding="utf-8")
        self.load_results()
        self.review_changed()
        self.statusBar().showMessage("Model changed. Your next review will use the selected model.")

    def build_results(self):
        layout = self.page("The model's report card", "How did it do?", "These are measured results on reviews the model did not learn from.")
        stats = QHBoxLayout()
        self.metrics_labels = []
        for name in ["REVIEWS GUESSED RIGHT", "REVIEWS IN THE EXAM", "LEARNING RECIPES TRIED"]:
            panel, box = card()
            box.addWidget(label(name, "Eyebrow"))
            value = label("—", "Metric")
            box.addWidget(value)
            self.metrics_labels.append(value)
            stats.addWidget(panel)
        layout.addLayout(stats)
        self.result_caption = label("", "Muted")
        layout.addWidget(self.result_caption)
        self.chart_choice = QComboBox()
        for name, file in [("Which words matter?", "feature_importance"), ("Where did it get confused?", "confusion_matrix"),
            ("Which learning recipe worked best?", "experiments"), ("Can it be confidently wrong?", "confidence"),
            ("Advanced: ROC and precision–recall", "curves"), ("Does confidence match reality?", "calibration"),
            ("Do longer reviews help?", "review_length")]:
            self.chart_choice.addItem(name, file)
        self.chart_choice.currentIndexChanged.connect(self.update_chart)
        layout.addWidget(self.chart_choice)
        panel, box = card()
        self.chart = Chart()
        box.addWidget(self.chart)
        layout.addWidget(panel)
        self.experiment_table = self.table(["Learning recipe", "Validation accuracy", "Validation F1"])
        self.experiment_table.setMinimumHeight(315)
        layout.addWidget(self.experiment_table)
        layout.addWidget(label("Confident mistakes", "Heading"))
        layout.addWidget(label("These are the wrong guesses the model was most sure about. A big confidence number does not make an answer true.", "Muted"))
        self.errors_text = QPlainTextEdit()
        self.errors_text.setReadOnly(True)
        self.errors_text.setMinimumHeight(280)
        layout.addWidget(self.errors_text)
        layout.addWidget(button("Save this chart as a picture", self.export_chart))

    def load_results(self):
        folder = self.model_dir if (self.model_dir / "metrics.json").exists() else ROOT / "report"
        metrics = read_json(folder, "metrics.json", {})
        data_name = metrics.get("dataset", "Official IMDB")
        self.model_caption.setText("CURRENT MODEL\n" + ("Original IMDB" if self.model_dir == ROOT / "artifacts/full" else data_name))
        if metrics:
            for value, text in zip(self.metrics_labels, [f'{metrics["test"]["accuracy"]:.1%}', f'{metrics["test_size"]:,}', "7"]):
                value.setText(text)
            self.result_caption.setText(f'Dataset: {data_name}. F1: {metrics["test"]["f1"]:.4f}. Original and custom-data scores use different exams.')
        experiments = read_json(folder, "experiments.json", [])
        self.experiment_table.setRowCount(len(experiments))
        for row, item in enumerate(experiments):
            self.set_row(self.experiment_table, row, [item["name"], f'{item["accuracy"]:.2%}', f'{item["f1"]:.4f}'])
        errors = read_json(folder, "errors.json", [])
        paragraphs = []
        for error in errors:
            paragraphs.append(f'Review #{error["index"]} · {error["confidence"]:.1%} confidence\n'
                f'True answer: {"liked it" if error["actual"] else "did not like it"}. Model guessed: {"liked it" if error["predicted"] else "did not like it"}.\n\n'
                + error["analysis"] + "\n\nTHE REVIEW\n" + error["text"])
        self.errors_text.setPlainText("\n\n────────────────────────\n\n".join(paragraphs) or "No incorrect predictions were recorded for this test set.")
        self.update_chart()

    def update_chart(self):
        folder = self.model_dir if (self.model_dir / "metrics.json").exists() else ROOT / "report"
        self.chart.set_image(folder / (self.chart_choice.currentData() + ".png"))

    def export_chart(self):
        folder = self.model_dir if (self.model_dir / "metrics.json").exists() else ROOT / "report"
        source = folder / (self.chart_choice.currentData() + ".png")
        if source.exists():
            target = ROOT / "exports" / source.name
            target.parent.mkdir(exist_ok=True)
            shutil.copy2(source, target)
            self.statusBar().showMessage(f"Picture saved to Nesteruks/exports/{target.name}")

    def build_learn(self):
        layout = self.page("A tiny guide", "It's a pattern finder.", "Think of a student learning from lots of movie reviews.")
        for title, text in [
            ("1. Read the schoolbooks", "The original examples are real IMDb reviews collected by Stanford University. We download the dataset through Hugging Face. Half are for learning and half are a final exam."),
            ("2. Turn words into numbers", "The computer cleans the writing and counts useful words and short phrases. “Wonderful” and “not good” can be useful clues."),
            ("3. Practice, then take an exam", "It tries seven learning recipes. Practice results choose the recipe. Hidden exam reviews tell us how well it works. Uploading new labeled reviews gives it different schoolbooks."),
            ("4. Make a guess", "Write an English movie review. The model chooses liked it or didn't like it. Confidence means how strongly it leans that way; it can still be wrong."),
            ("A fair warning about better models", "More examples or a fancier recipe can help, but improvement is not guaranteed. Sarcasm, mixed opinions and unusual words are tricky. A score from a tiny custom file is not proof it beats the original model."),
            ("Where do my files go?", "Uploaded teaching data is copied into Nesteruks/data/imports. New models stay in Nesteruks/artifacts/runs. Saved answers and pictures go into Nesteruks/exports. No review is sent to an AI service.")]:
            panel, box = card()
            box.addWidget(label(title, "Heading"))
            box.addWidget(label(text, "Muted"))
            layout.addWidget(panel)
        samples = read_json(ROOT / "report", "training_samples.json", [])
        if samples:
            panel, box = card()
            box.addWidget(label("Peek at the original schoolbooks", "Heading"))
            chooser = QComboBox()
            for i, sample in enumerate(samples):
                chooser.addItem(f'Example {i+1} · {"liked it" if sample["label"] else "did not like it"}')
            preview = QPlainTextEdit()
            preview.setReadOnly(True)
            preview.setMinimumHeight(240)
            def sample_changed(index):
                sample = samples[index]
                preview.setPlainText("ORIGINAL REVIEW\n" + sample["raw"] + "\n\nCLEANED REVIEW\n" + sample["cleaned"])
            chooser.currentIndexChanged.connect(sample_changed)
            sample_changed(0)
            box.addWidget(chooser)
            box.addWidget(preview)
            layout.addWidget(panel)

    @staticmethod
    def table(headers):
        table = QTableWidget(0, len(headers))
        table.setHorizontalHeaderLabels(headers)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        table.verticalHeader().hide()
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        table.setAlternatingRowColors(False)
        table.setShowGrid(False)
        return table

    @staticmethod
    def set_row(table, row, values):
        for col, value in enumerate(values):
            item = QTableWidgetItem(str(value))
            item.setToolTip(str(value))
            table.setItem(row, col, item)
        table.setRowHeight(row, 39)

    def start_job(self, kind, function):
        worker = Worker(kind, function)
        self.jobs[kind] = worker
        worker.signals.completed.connect(self.job_finished)
        self.pool.start(worker)

    @Slot(str, object, str)
    def job_finished(self, kind, result, error):
        self.jobs.pop(kind, None)
        if kind == "review":
            self.analyze_button.setEnabled(True)
            self.review.setReadOnly(False)
            if error:
                if "No such file" in error:
                    error = "The model needs its first lesson. Go to Teach the model and choose the original reviews."
                self.review_message.setText(error)
                return
            original_text, prediction = result
            if self.review.toPlainText() != original_text:
                self.review_message.setText("Your review changed while reading. Press Read my review again.")
                return
            positive = bool(prediction["label"])
            self.verdict.setText("Sounds like you liked it." if positive else "Sounds like you didn't like it.")
            self.verdict.setStyleSheet("color: #229b79;" if positive else "color: #cf5966;")
            self.ring.set_result(prediction["confidence"], positive)
            self.verdict_detail.setText("The model leans toward a positive review." if positive else "The model leans toward a negative review.")
            self.review_message.setText("Done. Try editing the review to see how the answer changes.")
            self.clear_signals()
            largest = max([abs(value) for _, value in prediction["features"]] or [1]) or 1
            for word, value in prediction["features"][:8]:
                row = QWidget()
                row_layout = QHBoxLayout(row)
                row_layout.setContentsMargins(0, 1, 0, 1)
                text = label(word)
                text.setMinimumWidth(140)
                row_layout.addWidget(text, 2)
                bar = QProgressBar()
                bar.setRange(0, 1000)
                bar.setValue(int(abs(value) / largest * 1000))
                bar.setTextVisible(False)
                color = "#229b79" if value > 0 else "#db6874"
                bar.setStyleSheet(f"QProgressBar::chunk {{ background: {color}; border-radius: 4px; }}")
                row_layout.addWidget(bar, 3)
                direction = label("+ liked it" if value > 0 else "− didn't like it", "Muted")
                direction.setMinimumWidth(105)
                row_layout.addWidget(direction)
                row.setToolTip(f"Exact log-odds contribution: {value:+.4f}")
                self.signals_layout.addWidget(row)
        elif kind == "batch":
            self.batch_button.setEnabled(True)
            if error:
                self.batch_message.setText(error)
                self.export_button.setEnabled(self.batch_frame is not None)
                return
            self.batch_frame = result
            shown = result.head(1000)
            self.batch_table.setRowCount(len(shown))
            for row, item in enumerate(shown.itertuples()):
                confidence = f"{item.confidence:.1%}" if item.confidence == item.confidence else "—"
                self.set_row(self.batch_table, row, [item.text, item.prediction, confidence])
            self.export_button.setEnabled(True)
            self.batch_message.setText(f"Checked {len(result):,} reviews. Showing the first {len(shown):,}; saving includes every answer.")
        elif kind == "upload":
            self.upload_button.setEnabled(self.process is None)
            self.teach_button.setEnabled(self.process is None)
            if error:
                self.upload_caption.setText(error)
                return
            self.training_upload, count = result
            self.source.setCurrentIndex(1)
            self.upload_caption.setText(f"Ready! {count:,} different labeled reviews copied into Nesteruks/data/imports.")

    def closeEvent(self, event):
        if self.jobs:
            QMessageBox.information(self, "One moment", "Please wait for the current file or review check to finish, then close the app.")
            event.ignore()
            return
        if self.process:
            answer = QMessageBox.question(self, "A lesson is running", "Stop the lesson and close the app? Your current model will stay safe.")
            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            self.process.kill()
            self.process.waitForFinished(5000)
        event.accept()


def configure_app(app):
    # Also supports offscreen previews, whose Qt platform does not discover Windows fonts.
    if sys.platform == "win32":
        fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
        for name in ("segoeui.ttf", "segoeuib.ttf", "seguisb.ttf"):
            if (fonts / name).exists():
                QFontDatabase.addApplicationFont(str(fonts / name))
    app.setFont(QFont("Segoe UI", 10))
    app.setStyle("Fusion")
    palette = QPalette()
    for role, color in [(QPalette.ColorRole.Window, "#f7f8fa"),
            (QPalette.ColorRole.Base, "#ffffff"), (QPalette.ColorRole.Text, "#24252b"),
            (QPalette.ColorRole.WindowText, "#24252b"), (QPalette.ColorRole.Button, "#ffffff"),
            (QPalette.ColorRole.ButtonText, "#24252b"), (QPalette.ColorRole.Highlight, "#3478f6"),
            (QPalette.ColorRole.HighlightedText, "#ffffff")]:
        palette.setColor(role, QColor(color))
    app.setPalette(palette)
    app.setStyleSheet(STYLE)


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Review Studio")
    app.setOrganizationName("Nesteruks")
    configure_app(app)
    window = Studio()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
