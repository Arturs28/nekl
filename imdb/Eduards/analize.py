"""IMDB sentimenta analīze ar paplašinātu atskaiti.

Palaišana (no jebkuras mapes):
    python analize.py              # visi eksperimenti un report/report.html
    python analize.py --predict    # pēc treniņa var ierakstīt savu atsauksmi

Darba gaita:
  1. Datu izpēte: klašu līdzsvars, garumi, HTML atliekas, vārdu biežumi.
  2. Teksta attīrīšana un bāzes modelis (TF-IDF + loģistiskā regresija).
  3. Eksperimenti validācijas kopā (20 % no treniņa, seed 42). Testa kopu
     eksperimentos neizmanto, tikai gala modelim.
  4. Gala modelis: labākā konfigurācija pēc validācijas, trenēta uz visa
     treniņa, novērtēta testa kopā (ar bootstrap intervālu un McNemar testu).
  5. Diagnostika: kļūdu matrica, ROC, PR, kalibrācija, pārliecība, garums,
     noliegumi, pārliecinātākās kļūdas un teksta "rentgens".

Atskaite: report/report.html, attēli PNG failos tajā pašā mapē.
"""

import argparse
import html
import json
import os
import re
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import chi2
from sklearn.calibration import calibration_curve
from sklearn.feature_extraction.text import (ENGLISH_STOP_WORDS, CountVectorizer,
                                             TfidfVectorizer)
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (accuracy_score, auc, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.svm import LinearSVC

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))  # mape imdb, kur ir load_data.py
from load_data import clean_text as shared_clean_text  # noqa: E402
from load_data import get_imdb_data  # noqa: E402

REPORT_DIR = os.path.join(HERE, "report")
SEED = 42
GREEN, RED, GREY, BLUE = "#2e7d32", "#c62828", "#9e9e9e", "#1565c0"

# Noliegumi un pastiprinājumi, kurus nedrīkst izmest kā stop-vārdus
NEGATIONS = {"not", "no", "nor", "never", "none", "nothing", "nobody", "neither",
             "nowhere", "cannot", "cant", "without", "against", "but", "very",
             "too", "least", "less", "few", "more", "most", "much", "only"}
STOP_KEEP_NEG = sorted(set(ENGLISH_STOP_WORDS) - NEGATIONS)

TOKEN_DEFAULT = r"(?u)\b\w\w+\b"          # sklearn noklusējums: "don't" -> "don"
TOKEN_APOS = r"(?u)\b\w[\w']*\w\b|\b\w\b"  # saglabā "don't", "isn't", arī "a", "i"


# ---------------------------------------------------------------- tīrīšana

TAG_RE = re.compile(r"<[^>]+>")
SPACE_RE = re.compile(r"\s+")


RATING_RE = re.compile(r"\b\d{1,2}(?:[.,]\d)?\s*(?:/|out of|of)\s*10\b|\b\d(?:[.,]\d)?\s*(?:/|out of)\s*5\b"
                       r"|\b\d{1,2}\s*stars?\b")


def strip_ratings(text):
    """Izņem skaitliskus vērtējumus (7/10, 8 out of 10, 4/5, 3 stars)."""
    return SPACE_RE.sub(" ", RATING_RE.sub(" ", text)).strip()


def clean(text):
    """HTML atšifrēšana, tagu (<br />) izmešana, mazie burti, atstarpes."""
    text = html.unescape(text)
    text = TAG_RE.sub(" ", text)
    text = text.replace("`", "'").replace("´", "'")
    return SPACE_RE.sub(" ", text).strip().lower()


# ------------------------------------------------------------ palīgrīki

class NBLogReg:
    """NB-SVM ideja (Wang & Manning, 2012): binārās pazīmes pareizina ar
    Naive Bayes log-attiecību r, tad trenē loģistisko regresiju."""

    def __init__(self, C=4.0, alpha=1.0):
        self.C, self.alpha = C, alpha

    def fit(self, X, y):
        y = np.asarray(y)
        X = (X > 0).astype(np.float64)
        p = self.alpha + X[y == 1].sum(axis=0)
        q = self.alpha + X[y == 0].sum(axis=0)
        self.r_ = np.asarray(np.log((p / p.sum()) / (q / q.sum()))).ravel()
        self.lr_ = LogisticRegression(C=self.C, solver="liblinear", max_iter=2000)
        self.lr_.fit(X.multiply(self.r_).tocsr(), y)
        self.coef_ = (self.lr_.coef_ * self.r_)  # svars oriģinālajai pazīmei
        return self

    def _tr(self, X):
        return (X > 0).astype(np.float64).multiply(self.r_).tocsr()

    def predict_proba(self, X):
        return self.lr_.predict_proba(self._tr(X))

    def predict(self, X):
        return self.lr_.predict(self._tr(X))


def make_vec(kind="tfidf", ngram=(1, 1), min_df=1, max_features=None,
             stop_words=None, sublinear=False, token=TOKEN_DEFAULT,
             analyzer="word", binary=False):
    common = dict(ngram_range=ngram, min_df=min_df, max_features=max_features,
                  stop_words=stop_words, lowercase=False, analyzer=analyzer,
                  dtype=np.float32)
    if analyzer == "word":
        common["token_pattern"] = token
    if kind == "count":
        return CountVectorizer(binary=binary, **common)
    return TfidfVectorizer(sublinear_tf=sublinear, binary=binary, **common)


def make_clf(name, C=1.0):
    if name == "logreg":
        return LogisticRegression(C=C, solver="liblinear", max_iter=2000)
    if name == "mnb":
        return MultinomialNB(alpha=0.5)
    if name == "cnb":
        return ComplementNB(alpha=0.5)
    if name == "svm":
        return LinearSVC(C=C * 0.25)
    if name == "sgd":
        return SGDClassifier(loss="modified_huber", alpha=2e-5, random_state=SEED)
    if name == "nblr":
        return NBLogReg(C=C)
    raise ValueError(name)


def scores_of(clf, X):
    """Nepārtraukts vērtējums ROC līknei (varbūtība vai attālums)."""
    if hasattr(clf, "predict_proba"):
        return clf.predict_proba(X)[:, 1]
    return clf.decision_function(X)


def run_config(cfg, tr_x, tr_y, va_x, va_y):
    t0 = time.perf_counter()
    vec = make_vec(**cfg.get("vec", {}))
    Xtr = vec.fit_transform(tr_x)
    Xva = vec.transform(va_x)
    clf = make_clf(cfg.get("clf", "logreg"), cfg.get("C", 1.0))
    clf.fit(Xtr, tr_y)
    pred = clf.predict(Xva)
    return {
        "acc": accuracy_score(va_y, pred),
        "f1": f1_score(va_y, pred),
        "auc": roc_auc_score(va_y, scores_of(clf, Xva)),
        "features": Xtr.shape[1],
        "seconds": time.perf_counter() - t0,
    }


_FIG_COUNT = [0]
_LV = str.maketrans("āčēģīķļņšūž", "acegiklnsuz")


def fig_to_b64(fig):
    """Saglabā attēlu mapē report/ un atgriež faila vārdu (relatīvu ceļu)."""
    _FIG_COUNT[0] += 1
    title = fig._suptitle.get_text() if fig._suptitle else fig.axes[0].get_title()
    slug = re.sub(r"[^a-z0-9]+", "_", title.lower().translate(_LV)).strip("_")[:40]
    name = f"{_FIG_COUNT[0]:02d}_{slug or 'attels'}.png"
    fig.savefig(os.path.join(REPORT_DIR, name), dpi=110, bbox_inches="tight")
    plt.close(fig)
    return name


def pct(x, d=2):
    return f"{100 * x:.{d}f} %".replace(".", ",")


def num(x, d=3):
    return f"{x:.{d}f}".replace(".", ",")


# ------------------------------------------------------------ eksperimenti

BASE = {"vec": {}, "clf": "logreg"}

EXPERIMENT_GROUPS = [
    ("Teksta attīrīšana", "Vai HTML tagu izmešana un apostrofu saglabāšana ko maina?", [
        ("Bez attīrīšanas (neapstrādāts teksts)", {"raw": True, **BASE}),
        ("Bāzes modelis: attīrīts teksts", BASE),
        ("Attīrīts + apostrofi (don't, isn't)", {"vec": {"token": TOKEN_APOS}}),
        ("Kopīgā load_data.clean_text (ar atslēgvārdu marķieriem)", {"shared": True, **BASE}),
        ("Attīrīts, bet skaitliskie vērtējumi (7/10 u. c.) izņemti", {"norating": True, **BASE}),
    ]),
    ("Vektorizācija", "Kā vārdus pārvērst skaitļos: skaits, klātbūtne vai TF-IDF?", [
        ("CountVectorizer (vārdu skaits)", {"vec": {"kind": "count"}}),
        ("Binārs (ir / nav)", {"vec": {"kind": "count", "binary": True}}),
        ("TF-IDF (bāze)", BASE),
        ("TF-IDF ar sublinear_tf (1 + log tf)", {"vec": {"sublinear": True}}),
    ]),
    ("N-grammas", "Vai vārdu pāri un trijnieki palīdz atšķirt „good” no „not good”?", [
        ("(1, 1) tikai vārdi", BASE),
        ("(1, 2) vārdi + pāri", {"vec": {"ngram": (1, 2), "min_df": 2}}),
        ("(1, 3) + trijnieki", {"vec": {"ngram": (1, 3), "min_df": 2}}),
        ("(2, 2) tikai pāri", {"vec": {"ngram": (2, 2), "min_df": 2}}),
        ("Burtu n-grammas char_wb (2, 5)", {"vec": {"analyzer": "char_wb", "ngram": (2, 5), "min_df": 3}}),
    ]),
    ("Vārdnīcas izmērs", "Cik vārdu patiešām vajag? (unigrammas + bigrammas)", [
        ("max_features = 1 000", {"vec": {"ngram": (1, 2), "max_features": 1000}}),
        ("max_features = 5 000", {"vec": {"ngram": (1, 2), "max_features": 5000}}),
        ("max_features = 20 000", {"vec": {"ngram": (1, 2), "max_features": 20000}}),
        ("max_features = 50 000", {"vec": {"ngram": (1, 2), "max_features": 50000}}),
        ("max_features = 200 000", {"vec": {"ngram": (1, 2), "max_features": 200000}}),
        ("bez ierobežojuma, min_df = 1", {"vec": {"ngram": (1, 2), "min_df": 1}}),
        ("bez ierobežojuma, min_df = 5", {"vec": {"ngram": (1, 2), "min_df": 5}}),
    ]),
    ("Stop-vārdi", "Vai biežo vārdu izmešana palīdz? Noliegumi ir sentimenta nesēji.", [
        ("Bez stop-vārdiem (bāze, 1–2)", {"vec": {"ngram": (1, 2), "min_df": 2}}),
        ("stop_words='english'", {"vec": {"ngram": (1, 2), "min_df": 2, "stop_words": "english"}}),
        ("english, bet noliegumi paturēti", {"vec": {"ngram": (1, 2), "min_df": 2, "stop_words": STOP_KEEP_NEG}}),
    ]),
    ("Klasifikatori", "Viena un tā pati vektorizācija (TF-IDF 1–2, sublinear), dažādi algoritmi", [
        ("Multinomial Naive Bayes", {"vec": {"ngram": (1, 2), "min_df": 2, "sublinear": True}, "clf": "mnb"}),
        ("Complement Naive Bayes", {"vec": {"ngram": (1, 2), "min_df": 2, "sublinear": True}, "clf": "cnb"}),
        ("Loģistiskā regresija", {"vec": {"ngram": (1, 2), "min_df": 2, "sublinear": True}, "clf": "logreg", "C": 4}),
        ("Lineārais SVM", {"vec": {"ngram": (1, 2), "min_df": 2, "sublinear": True}, "clf": "svm", "C": 4}),
        ("SGD (modified Huber)", {"vec": {"ngram": (1, 2), "min_df": 2, "sublinear": True}, "clf": "sgd"}),
        ("NB-LogReg (binārs 1–3, NB svari)", {"vec": {"kind": "count", "binary": True, "ngram": (1, 3), "min_df": 2, "token": TOKEN_APOS}, "clf": "nblr", "C": 4}),
    ]),
]

# Gala modeļa kandidāti (visiem ir predict_proba). Labāko izvēlas pēc validācijas.
FINAL_CANDIDATES = [
    ("TF-IDF 1–2, sublinear, apostrofi, LogReg C=4",
     {"vec": {"ngram": (1, 2), "min_df": 2, "sublinear": True, "token": TOKEN_APOS}, "clf": "logreg", "C": 4}),
    ("TF-IDF 1–3, sublinear, apostrofi, LogReg C=8",
     {"vec": {"ngram": (1, 3), "min_df": 2, "sublinear": True, "token": TOKEN_APOS}, "clf": "logreg", "C": 8}),
    ("NB-LogReg binārs 1–3, apostrofi, C=4",
     {"vec": {"kind": "count", "binary": True, "ngram": (1, 3), "min_df": 2, "token": TOKEN_APOS}, "clf": "nblr", "C": 4}),
]


def texts_for(cfg, cleaned, raw, shared, norating):
    if cfg.get("norating"):
        return norating
    if cfg.get("raw"):
        return raw
    if cfg.get("shared"):
        return shared
    return cleaned


# ------------------------------------------------------------ grafiki

def plot_data_overview(tr_raw, tr_y):
    lens = np.array([len(t.split()) for t in tr_raw])
    y = np.asarray(tr_y)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    bins = np.logspace(np.log10(5), np.log10(2500), 50)
    ax[0].hist(lens[y == 1], bins=bins, alpha=.6, color=GREEN, label="pozitīvas")
    ax[0].hist(lens[y == 0], bins=bins, alpha=.6, color=RED, label="negatīvas")
    ax[0].set_xscale("log")
    ax[0].set_xlabel("vārdu skaits atsauksmē (log skala)")
    ax[0].set_ylabel("atsauksmju skaits")
    ax[0].set_title("Atsauksmju garums pēc klases")
    ax[0].legend()
    ax[1].bar(["negatīvas (0)", "pozitīvas (1)"], [np.sum(y == 0), np.sum(y == 1)],
              color=[RED, GREEN])
    ax[1].set_title("Klašu līdzsvars treniņa kopā")
    for i, v in enumerate([np.sum(y == 0), np.sum(y == 1)]):
        ax[1].text(i, v / 2, f"{v}", ha="center", color="white", fontsize=12)
    return fig_to_b64(fig), lens


def plot_zipf(tr_clean):
    cv = CountVectorizer(token_pattern=TOKEN_APOS, lowercase=False)
    X = cv.fit_transform(tr_clean)
    freq = np.sort(np.asarray(X.sum(axis=0)).ravel())[::-1]
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ranks = np.arange(1, len(freq) + 1)
    ax.loglog(ranks, freq, color=BLUE)
    ax.loglog(ranks, freq[0] / ranks, "--", color=GREY, label="Cipfa likums ~ 1/rangs")
    ax.set_xlabel("vārda rangs")
    ax.set_ylabel("biežums")
    ax.set_title("Vārdu biežuma sadalījums")
    ax.legend()
    vocab = len(freq)
    once = int(np.sum(freq == 1))
    top100_share = freq[:100].sum() / freq.sum()
    return fig_to_b64(fig), vocab, once, top100_share


def log_odds(tr_clean, tr_y, min_df):
    cv = CountVectorizer(token_pattern=TOKEN_APOS, lowercase=False, min_df=min_df,
                         stop_words=STOP_KEEP_NEG)
    X = cv.fit_transform(tr_clean)
    y = np.asarray(tr_y)
    pos = np.asarray(X[y == 1].sum(axis=0)).ravel() + 1
    neg = np.asarray(X[y == 0].sum(axis=0)).ravel() + 1
    lo = np.log(pos / pos.sum()) - np.log(neg / neg.sum())
    return cv.get_feature_names_out(), lo, pos + neg


def plot_log_odds(tr_clean, tr_y, k=20, min_df=20):
    """Raksturīgākie vārdi katrai klasei pēc log-izredžu attiecības."""
    cv = CountVectorizer(token_pattern=TOKEN_APOS, lowercase=False, min_df=min_df,
                         stop_words=STOP_KEEP_NEG)
    X = cv.fit_transform(tr_clean)
    y = np.asarray(tr_y)
    pos = np.asarray(X[y == 1].sum(axis=0)).ravel() + 1
    neg = np.asarray(X[y == 0].sum(axis=0)).ravel() + 1
    lo = np.log(pos / pos.sum()) - np.log(neg / neg.sum())
    names = cv.get_feature_names_out()
    top_p = np.argsort(lo)[-k:]
    top_n = np.argsort(lo)[:k][::-1]
    fig, ax = plt.subplots(1, 2, figsize=(11, 5))
    ax[0].barh(names[top_n], -lo[top_n], color=RED)
    ax[0].set_title("Raksturīgi negatīvām")
    ax[0].set_xlabel("|log izredžu attiecība|")
    ax[1].barh(names[top_p], lo[top_p], color=GREEN)
    ax[1].set_title("Raksturīgi pozitīvām")
    ax[1].set_xlabel("log izredžu attiecība")
    fig.suptitle(f"Vārdi bez modeļa: biežumu attiecība klasēs (vārds vismaz {min_df} atsauksmēs)")
    return fig_to_b64(fig)


def plot_group(name, rows, base_acc):
    labels = [r["name"] for r in rows]
    accs = np.array([r["acc"] for r in rows]) * 100
    f1s = np.array([r["f1"] for r in rows]) * 100
    fig, ax = plt.subplots(figsize=(10, 0.5 * len(rows) + 1.4))
    yy = np.arange(len(rows))
    ax.barh(yy - 0.2, accs, height=0.38, color=BLUE, label="Accuracy")
    ax.barh(yy + 0.2, f1s, height=0.38, color="#90caf9", label="F1")
    ax.axvline(base_acc * 100, color=GREY, ls="--", lw=1, label="bāzes modelis")
    for i, a in enumerate(accs):
        ax.text(a + 0.05, i - 0.2, f"{a:.2f}".replace(".", ","), va="center", fontsize=8)
    ax.set_yticks(yy)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    lo = min(accs.min(), f1s.min())
    ax.set_xlim(max(50, lo - 1.5), min(100, max(accs.max(), f1s.max()) + 1.2))
    ax.set_xlabel("validācijas kopa, %")
    ax.set_title(name)
    ax.legend(loc="lower right", fontsize=8)
    return fig_to_b64(fig)


def plot_progress(steps):
    fig, ax = plt.subplots(figsize=(10, 3.8))
    names = [s[0] for s in steps]
    accs = [s[1] * 100 for s in steps]
    colors = [GREY] + [BLUE] * (len(steps) - 2) + [GREEN]
    ax.bar(range(len(steps)), accs, color=colors)
    for i, a in enumerate(accs):
        ax.text(i, a + 0.1, f"{a:.2f}".replace(".", ","), ha="center", fontsize=9)
    ax.set_xticks(range(len(steps)))
    ax.set_xticklabels(names, rotation=15, ha="right", fontsize=9)
    ax.set_ylim(min(accs) - 2, max(accs) + 1)
    ax.set_ylabel("Accuracy, %")
    ax.set_title("Ceļš no bāzes modeļa līdz gala modelim (validācijas kopa)")
    return fig_to_b64(fig)


def plot_c_curve(tr_x, tr_y, va_x, va_y):
    vec = make_vec(ngram=(1, 2), min_df=2, sublinear=True, token=TOKEN_APOS)
    Xtr = vec.fit_transform(tr_x)
    Xva = vec.transform(va_x)
    Cs = [0.03, 0.1, 0.3, 1, 2, 4, 8, 16, 32, 100]
    tr_acc, va_acc = [], []
    for C in Cs:
        clf = make_clf("logreg", C).fit(Xtr, tr_y)
        tr_acc.append(accuracy_score(tr_y, clf.predict(Xtr)))
        va_acc.append(accuracy_score(va_y, clf.predict(Xva)))
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.semilogx(Cs, np.array(tr_acc) * 100, "o-", color=GREY, label="treniņa kopa")
    ax.semilogx(Cs, np.array(va_acc) * 100, "o-", color=BLUE, label="validācijas kopa")
    best = int(np.argmax(va_acc))
    ax.annotate(f"labākais C = {Cs[best]}", (Cs[best], va_acc[best] * 100),
                xytext=(10, -25), textcoords="offset points",
                arrowprops=dict(arrowstyle="->"))
    ax.set_xlabel("C (mazāks = stiprāka regularizācija)")
    ax.set_ylabel("Accuracy, %")
    ax.set_title("Regularizācija: pārmācīšanās un nepietiekama mācīšanās")
    ax.legend()
    return fig_to_b64(fig), list(zip(Cs, tr_acc, va_acc))


def plot_learning_curve(tr_x, tr_y, va_x, va_y):
    rng = np.random.RandomState(SEED)
    order = rng.permutation(len(tr_x))
    fracs = [0.02, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0]
    tr_x = np.asarray(tr_x, dtype=object)
    tr_y = np.asarray(tr_y)
    res = {"NB (1)": [], "LogReg (1)": [], "LogReg (1–2)": []}
    sizes = []
    for f in fracs:
        idx = order[: int(f * len(order))]
        sizes.append(len(idx))
        for key, cfg in [
            ("NB (1)", {"vec": {"kind": "count"}, "clf": "mnb"}),
            ("LogReg (1)", BASE),
            ("LogReg (1–2)", {"vec": {"ngram": (1, 2), "min_df": 2, "sublinear": True, "token": TOKEN_APOS}, "clf": "logreg", "C": 4}),
        ]:
            r = run_config(cfg, list(tr_x[idx]), tr_y[idx], va_x, va_y)
            res[key].append(r["acc"])
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for (key, accs), c in zip(res.items(), [RED, GREY, BLUE]):
        ax.semilogx(sizes, np.array(accs) * 100, "o-", color=c, label=key)
    ax.set_xlabel("treniņa atsauksmju skaits")
    ax.set_ylabel("validācijas Accuracy, %")
    ax.set_title("Mācīšanās līkne: cik daudz datu vajag?")
    ax.legend()
    return fig_to_b64(fig), sizes, res


def plot_top_features(names, coef, k=15, title="", only_ngrams=None):
    mask = np.ones_like(coef, dtype=bool)
    if only_ngrams is not None:
        n_words = np.array([len(n.split()) for n in names])
        mask = n_words >= only_ngrams
    idx = np.where(mask)[0]
    order = idx[np.argsort(coef[idx])]
    neg, pos = order[:k], order[-k:]
    fig, ax = plt.subplots(figsize=(9, 6))
    sel = np.concatenate([neg, pos])
    vals = coef[sel]
    ax.barh(range(len(sel)), vals, color=[RED] * k + [GREEN] * k)
    ax.set_yticks(range(len(sel)))
    ax.set_yticklabels(names[sel])
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("modeļa svars (koeficients)")
    ax.set_title(title)
    return fig_to_b64(fig)


def plot_confusion(cm):
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.imshow(cm, cmap="Blues")
    lab = [["TN", "FP"], ["FN", "TP"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{lab[i][j]}\n{cm[i, j]}\n({cm[i, j] / cm.sum() * 100:.1f} %)".replace(".", ","),
                    ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=11)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["negatīva", "pozitīva"])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["negatīva", "pozitīva"])
    ax.set_xlabel("modeļa prognoze")
    ax.set_ylabel("patiesā klase")
    ax.set_title("Kļūdu matrica (testa kopa)")
    return fig_to_b64(fig)


def plot_roc_pr(y, p, p_base):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for prob, name, c in [(p_base, "bāzes modelis", GREY), (p, "gala modelis", BLUE)]:
        fpr, tpr, _ = roc_curve(y, prob)
        ax[0].plot(fpr, tpr, color=c, label=f"{name} (AUC {auc(fpr, tpr):.4f})".replace(".", ","))
        pr, rc, _ = precision_recall_curve(y, prob)
        ax[1].plot(rc, pr, color=c, label=f"{name} (AUC {auc(rc, pr):.4f})".replace(".", ","))
    ax[0].plot([0, 1], [0, 1], ":", color="black", lw=0.8)
    ax[0].set_xlabel("False Positive Rate")
    ax[0].set_ylabel("True Positive Rate (recall)")
    ax[0].set_title("ROC līkne")
    ax[1].set_xlabel("Recall")
    ax[1].set_ylabel("Precision")
    ax[1].set_title("Precision–Recall līkne")
    ax[1].set_ylim(0.5, 1.01)
    for a in ax:
        a.legend(loc="lower right" if a is ax[0] else "lower left")
    return fig_to_b64(fig)


def plot_threshold(y, p):
    th = np.linspace(0.05, 0.95, 91)
    acc = [accuracy_score(y, p >= t) for t in th]
    prec = [precision_score(y, p >= t, zero_division=0) for t in th]
    rec = [recall_score(y, p >= t) for t in th]
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.plot(th, np.array(acc) * 100, color=BLUE, label="Accuracy")
    ax.plot(th, np.array(prec) * 100, color=GREEN, label="Precision (pozitīvā)")
    ax.plot(th, np.array(rec) * 100, color=RED, label="Recall (pozitīvā)")
    ax.axvline(0.5, color=GREY, ls="--", lw=1)
    ax.set_xlabel("slieksnis: pozitīva, ja P ≥ slieksnis")
    ax.set_ylabel("%")
    ax.set_ylim(50, 100)
    ax.set_title("Klasifikācijas sliekšņa ietekme")
    ax.legend()
    return fig_to_b64(fig)


def plot_confidence(y, p):
    pred = (p >= 0.5).astype(int)
    conf = np.maximum(p, 1 - p)
    ok = pred == y
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    bins = np.linspace(0, 1, 41)
    ax[0].hist(p[ok], bins=bins, color=BLUE, alpha=.7, label="pareizas")
    ax[0].hist(p[~ok], bins=bins, color=RED, alpha=.8, label="kļūdainas")
    ax[0].set_xlabel("P(pozitīva)")
    ax[0].set_ylabel("atsauksmju skaits")
    ax[0].set_yscale("log")
    ax[0].set_title("Prognozēto varbūtību sadalījums")
    ax[0].legend()
    edges = np.array([0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0001])
    accs, counts, labels = [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (conf >= a) & (conf < b)
        counts.append(int(m.sum()))
        accs.append(ok[m].mean() if m.any() else np.nan)
        labels.append(f"{int(a * 100)}–{min(100, int(round(b * 100)))}")
    ax[1].bar(labels, np.array(accs) * 100, color=BLUE)
    for i, (a, c) in enumerate(zip(accs, counts)):
        ax[1].text(i, a * 100 + 0.5, f"n={c}", ha="center", fontsize=8)
    ax[1].set_ylim(40, 105)
    ax[1].set_xlabel("modeļa pārliecība, %")
    ax[1].set_ylabel("Accuracy, %")
    ax[1].set_title("Precizitāte pēc pārliecības")
    return fig_to_b64(fig), list(zip(labels, counts, accs))


def plot_calibration(y, p, p_base):
    fig, ax = plt.subplots(figsize=(5, 4.2))
    for prob, name, c in [(p_base, "bāzes modelis", GREY), (p, "gala modelis", BLUE)]:
        frac, mean = calibration_curve(y, prob, n_bins=15, strategy="quantile")
        ax.plot(mean, frac, "o-", color=c, ms=4, label=name)
    ax.plot([0, 1], [0, 1], ":", color="black", lw=0.8, label="ideāli kalibrēts")
    ax.set_xlabel("prognozētā P(pozitīva)")
    ax.set_ylabel("patiesā pozitīvo daļa")
    ax.set_title("Kalibrācija: vai 80 % nozīmē 80 %?")
    ax.legend()
    return fig_to_b64(fig)


def plot_length(lens, y, pred, n_bins=8):
    q = np.quantile(lens, np.linspace(0, 1, n_bins + 1))
    acc, labels, pos_share = [], [], []
    for i in range(n_bins):
        m = (lens >= q[i]) & ((lens < q[i + 1]) if i < n_bins - 1 else (lens <= q[i + 1]))
        acc.append((pred[m] == y[m]).mean())
        pos_share.append(y[m].mean())
        labels.append(f"{int(q[i])}–{int(q[i + 1])}")
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].bar(labels, np.array(acc) * 100, color=BLUE)
    ax[0].set_ylim(min(acc) * 100 - 3, 100)
    ax[0].set_title("Modeļa precizitāte pēc atsauksmes garuma")
    ax[0].set_xlabel("vārdu skaits (vienādi lielas grupas)")
    ax[0].set_ylabel("Accuracy, %")
    ax[1].bar(labels, np.array(pos_share) * 100, color=GREEN)
    ax[1].axhline(50, color=GREY, ls="--")
    ax[1].set_title("Pozitīvo atsauksmju daļa pēc garuma")
    ax[1].set_xlabel("vārdu skaits")
    ax[1].set_ylabel("pozitīvas, %")
    for a in ax:
        a.tick_params(axis="x", rotation=30, labelsize=8)
    return fig_to_b64(fig), list(zip(labels, acc, pos_share))


# ------------------------------------------------------------ vārdu mākoņi

CLOUD_STOP = set(ENGLISH_STOP_WORDS) | {"movie", "film", "movies", "films", "br", "one", "just",
                                         "like", "really", "story", "time", "people", "make",
                                         "made", "way", "character", "characters", "scene",
                                         "scenes", "watch", "seen", "think", "know", "say",
                                         "does", "did", "thing", "things", "it's", "i'm"}


def _cloud(freqs, color):
    from wordcloud import WordCloud
    freqs = {k: float(v) for k, v in freqs.items() if v > 0}
    wc = WordCloud(width=700, height=420, background_color="white", max_words=90,
                   prefer_horizontal=0.95, random_state=SEED,
                   color_func=lambda *a, **k: color)
    return wc.generate_from_frequencies(freqs)


def plot_cloud_pair(left, right, titles, suptitle, colors=(RED, GREEN)):
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
    for a, fr, t, c in zip(ax, (left, right), titles, colors):
        a.imshow(_cloud(fr, c), interpolation="bilinear")
        a.set_title(t)
        a.axis("off")
    fig.suptitle(suptitle)
    return fig_to_b64(fig)


def count_words(texts, stop=CLOUD_STOP, ngram=(1, 1), min_df=1):
    cv = CountVectorizer(token_pattern=TOKEN_APOS, lowercase=False, stop_words=sorted(stop),
                         ngram_range=ngram, min_df=min_df)
    X = cv.fit_transform(texts)
    return dict(zip(cv.get_feature_names_out(), np.asarray(X.sum(axis=0)).ravel()))


AFTER_NOT_RE = re.compile(r"\b(?:not|never|n't|no)\s+(?:very\s+|really\s+|so\s+|that\s+|even\s+|a\s+|the\s+)?([a-z]{3,})")


def after_not(texts):
    out = {}
    for t in texts:
        for w in AFTER_NOT_RE.findall(t.replace("n't", " n't")):
            if w not in CLOUD_STOP:
                out[w] = out.get(w, 0) + 1
    return out


def make_clouds(tr_clean, tr_y, names, coef, te_clean, te_y, pred, p):
    """Vārdu mākoņi dažādos kontekstos. Atgriež sarakstu (attēls, nosaukums, kā lasīt, ko redzam)."""
    y = np.asarray(tr_y)
    pos_t = [t for t, l in zip(tr_clean, y) if l == 1]
    neg_t = [t for t, l in zip(tr_clean, y) if l == 0]
    out = []

    fp_, fn_ = count_words(neg_t, min_df=5), count_words(pos_t, min_df=5)
    out.append((plot_cloud_pair(fp_, fn_, ("negatīvās atsauksmes", "pozitīvās atsauksmes"),
                                "1. Vienkārši biežākie vārdi katrā klasē"),
                "Biežākie vārdi",
                "Vārda lielums ir proporcionāls tam, cik reizes tas sastopams klases atsauksmēs "
                "(stop-vārdi un vārdi movie, film, story u. c. izņemti).",
                "Lielākais vārds <b>negatīvajās</b> atsauksmēs ir <i>good</i> (lielāks nekā <i>bad</i>), "
                "jo raksta „not good”, „good actors, but…”, „the only good thing”. <i>great, better, best, "
                "love</i> arī ir abās pusēs. Atšķiras tikai daži vārdi: <i>bad, worst, plot, acting</i> pret "
                "<i>great, best, love, life</i>. Biežums viens pats sentimentu nenosaka, modelim vajag svarus."))

    names_lo, lo, tot = log_odds(tr_clean, tr_y, min_df=100)
    neg_fr = {w: -v for w, v in zip(names_lo, lo) if v < 0}
    pos_fr = {w: v for w, v in zip(names_lo, lo) if v > 0}
    out.append((plot_cloud_pair(neg_fr, pos_fr, ("raksturīgi negatīvām", "raksturīgi pozitīvām"),
                                "2. Raksturīgākie vārdi (log izredžu attiecība, vārds ≥ 100 atsauksmēs)"),
                "Raksturīgie vārdi",
                "Lielums ir log izredžu attiecība: cik reizes vārds biežāk sastopams vienā klasē nekā "
                "otrā. Retie vārdi un īpašvārdi izslēgti ar slieksni 100 atsauksmes.",
                "Tagad sentiments ir skaidrs: <i>unwatchable, stinker, atrocious, pointless, drivel, "
                "incoherent, unfunny</i> pret <i>flawless, superbly, perfection, breathtaking, refreshing, "
                "captures</i>. Interesants ir <i>mst3k</i> (Mystery Science Theater 3000, raidījums, kas "
                "izsmej sliktas filmas): ja atsauksmē to piemin, filma gandrīz noteikti ir slikta. Spēcīgākie "
                "vārdi nav paši biežākie, bet gan retāki, „krāsaināki” vārdi."))

    n_words = np.array([len(n.split()) for n in names])
    m1, m2 = n_words == 1, n_words >= 2
    out.append((plot_cloud_pair({names[i]: -coef[i] for i in np.where(m1 & (coef < 0))[0]},
                                {names[i]: coef[i] for i in np.where(m1 & (coef > 0))[0]},
                                ("negatīvs svars", "pozitīvs svars"),
                                "3. Gala modeļa svari: atsevišķi vārdi"),
                "Modeļa vārdi",
                "Lielums ir gala modeļa koeficients (cik stipri vārds velk uz klasi), nevis biežums.",
                "Modeļa vārdi lielā mērā sakrīt ar 2. mākoni (<i>unfunny, poorly, laughable, worst, "
                "stinker</i> pret <i>excellently, refreshing, superbly, excellent</i>), bet starp tiem ir arī "
                "<b>īpašvārdi</b>: <i>edie, chavez, brashear, goldsworthy, blackie</i> pozitīvajā pusē, "
                "<i>wayans, thunderbirds, greenaway's, seagal</i> negatīvajā. Tos modelis iemācījās no "
                "konkrētām filmām treniņa kopā; testa kopā ir citas filmas, tāpēc tie nepalīdz, bet arī "
                "nekaitē."))
    out.append((plot_cloud_pair({names[i]: -coef[i] for i in np.where(m2 & (coef < 0))[0]},
                                {names[i]: coef[i] for i in np.where(m2 & (coef > 0))[0]},
                                ("negatīvas frāzes", "pozitīvas frāzes"),
                                "4. Gala modeļa svari: frāzes (2–3 vārdi)"),
                "Modeļa frāzes",
                "Tas pats, tikai bigrammas un trigrammas.",
                "Frāžu mākoņos dominē <b>autoru vērtējumi</b>: <i>3 10, 4 10, 2 10, 1 2 from</i> pret "
                "<i>7 10, 7 out of, it a 9, 8 10</i>. Starp tiem ir frāzes, ko atsevišķi vārdi nepasaka: "
                "<i>not worth, save yourself, wanted to like, hours of my, i had high (hopes)</i> pret "
                "<i>definitely worth, well worth, i love this, highly recommended, a real treat</i>. "
                "„wanted to like” ir negatīva, lai gan satur „like”; „i had high” ir vilšanās sākums."))

    out.append((plot_cloud_pair(after_not(neg_t), after_not(pos_t),
                                ("pēc not / never / n't negatīvās", "pēc not / never / n't pozitīvās"),
                                "5. Kas seko noliegumam?"),
                "Pēc nolieguma",
                "Vārdi, kas seko tieši aiz <i>not, never, no, n't</i> (izlaižot very, really, so, a, the).",
                "Negatīvajās noliegums stāv pirms pozitīva vārda: <i>not good, not funny, not worth, "
                "don't waste, don't care, don't believe, don't bother</i>. Pozitīvajās tas veido "
                "<b>idiomas ar pozitīvu nozīmi</b>: <i>can't help</i> (but love it), <i>doesn't matter</i>, "
                "<i>don't want</i> (it to end), <i>not quite, not sure, never forget, can't wait</i>. Arī "
                "<i>bad</i> ir abās pusēs („not bad”). Tāpēc noliegumu nevar vienkārši „apgriezt”: nozīmi "
                "nosaka visa frāze."))

    te_y = np.asarray(te_y)
    conf = np.maximum(p, 1 - p)
    fp_idx = np.where((pred == 1) & (te_y == 0) & (conf > 0.8))[0]
    fn_idx = np.where((pred == 0) & (te_y == 1) & (conf > 0.8))[0]
    fp_fr = count_words([te_clean[i] for i in fp_idx], min_df=3)
    fn_fr = count_words([te_clean[i] for i in fn_idx], min_df=3)
    out.append((plot_cloud_pair(fn_fr, fp_fr,
                                (f"pozitīvas, bet modelis teica negatīva ({len(fn_idx)})",
                                 f"negatīvas, bet modelis teica pozitīva ({len(fp_idx)})"),
                                "6. Pārliecinātās kļūdas (pārliecība > 80 %): biežākie vārdi",
                                colors=(RED, GREEN)),
                "Kļūdu vārdi",
                "Biežākie vārdi testa atsauksmēs, kurās modelis kļūdījās ar pārliecību virs 80 %. "
                "Krāsa rāda modeļa prognozi, nevis patieso klasi.",
                "Abās pusēs lielākais ir <i>good</i>. Kreisajā (patiesi pozitīvas, modelis teica "
                "negatīva) daudz <i>bad, horror, funny, plot, don't, better</i>: šausmu un komēdiju "
                "atsauksmes, kur „bad” un „horror” apraksta žanru, un salīdzinājumi („better than…”). "
                "Labajā (patiesi negatīvas, modelis teica pozitīva) <i>great, love, best, life</i>: "
                "autori stāsta, ko gaidīja vai kas citās filmās bija labs („I love the book, but…”, "
                "„the best part was the trailer”)."))
    return out


# ------------------------------------------------------------ teksta rentgens

WORD_RE = re.compile(TOKEN_APOS)


def token_contributions(text, vec, coef):
    """Vārdi ar pozīcijām un ieguldījumu: unigrammas svars + puse no blakus
    esošo bigrammu svariem (tikai tām n-grammām, kas ir vārdnīcā)."""
    vocab = vec.vocabulary_
    toks = [(m.group(0), m.start(), m.end()) for m in WORD_RE.finditer(text)]
    w = np.zeros(len(toks))
    words = [t[0] for t in toks]
    for i, wd in enumerate(words):
        j = vocab.get(wd)
        if j is not None:
            w[i] += coef[j]
        if i + 1 < len(words):
            j = vocab.get(wd + " " + words[i + 1])
            if j is not None:
                w[i] += coef[j] / 2
                w[i + 1] += coef[j] / 2
    return toks, w


def xray_html(text, vec, coef, max_words=220):
    """Katru vārdu iekrāso pēc tā ieguldījuma (sk. token_contributions)."""
    toks, w = token_contributions(text, vec, coef)
    scale = max(1e-9, np.percentile(np.abs(w), 98))
    out, last = [], 0
    for (wd, a, b), val in zip(toks[:max_words], w[:max_words]):
        out.append(html.escape(text[last:a]))
        s = min(1.0, abs(val) / scale)
        if s < 0.08:
            out.append(html.escape(wd))
        else:
            rgb = "46,125,50" if val > 0 else "198,40,40"
            out.append(f'<span style="background:rgba({rgb},{s * 0.75:.2f})" '
                       f'title="{val:+.3f}">{html.escape(wd)}</span>')
        last = b
    rest = "" if len(toks) <= max_words else " …"
    if len(toks) <= max_words:
        out.append(html.escape(text[last:]))
    return "".join(out) + rest


# ------------------------------------------------------------ statistika

def bootstrap_ci(y, pred, n=2000, seed=SEED):
    rng = np.random.RandomState(seed)
    ok = (np.asarray(y) == np.asarray(pred)).astype(float)
    m = len(ok)
    vals = [ok[rng.randint(0, m, m)].mean() for _ in range(n)]
    return np.percentile(vals, [2.5, 97.5])


def mcnemar(y, a, b):
    ra, rb = a == y, b == y
    n01 = int(np.sum(ra & ~rb))   # bāze pareizi, gala kļūda
    n10 = int(np.sum(~ra & rb))   # bāze kļūda, gala pareizi
    stat = (abs(n01 - n10) - 1) ** 2 / max(1, n01 + n10)
    return n01, n10, stat, 1 - chi2.cdf(stat, 1)


# ------------------------------------------------------------ manas atsauksmes

MY_REVIEWS = [
    "This movie was absolutely wonderful, I loved every minute of it.",
    "A boring, predictable mess. I want my two hours back.",
    "The film is not bad at all.",
    "The film is not good at all.",
    "I expected a masterpiece and got a waste of time.",
    "Oh great, another two hours of my life I will never get back. Brilliant.",
    "The acting was terrible but the story was so touching that I cried.",
    "It is a horror movie with blood, murder and screaming victims.",
    "Not the worst movie I have seen, but far from the best.",
    "10/10 would watch again",
    "The worst thing about this film is that it ends.",
    "Mediocre.",
]


def predict_text(text, vec, clf):
    p = clf.predict_proba(vec.transform([clean(text)]))[0, 1]
    return p


# ------------------------------------------------------------ HTML

CSS = """
body{font-family:Segoe UI,Arial,sans-serif;max-width:1100px;margin:0 auto;padding:24px 32px;
     color:#212121;line-height:1.5;background:#fafafa}
h1{margin-bottom:4px} h2{border-bottom:2px solid #1565c0;padding-bottom:4px;margin-top:44px}
h3{margin-top:28px;color:#1565c0}
.sub{color:#616161;margin-top:0}
table{border-collapse:collapse;margin:12px 0;font-size:14px;background:white}
th,td{border:1px solid #ddd;padding:5px 10px;text-align:left;vertical-align:top}
th{background:#e3f2fd} td.n{text-align:right;font-variant-numeric:tabular-nums}
tr.best td{background:#e8f5e9;font-weight:600}
img{max-width:100%;display:block;margin:10px 0;background:white;border:1px solid #eee}
.toc{background:white;border:1px solid #ddd;padding:12px 24px;columns:2}
.toc a{text-decoration:none}
.kpi{display:flex;gap:14px;flex-wrap:wrap;margin:14px 0}
.kpi div{background:white;border:1px solid #ddd;border-radius:6px;padding:10px 18px;min-width:120px}
.kpi b{display:block;font-size:24px;color:#1565c0}
.note{background:#fff8e1;border-left:4px solid #ffb300;padding:8px 14px;margin:12px 0}
.review{background:white;border:1px solid #ddd;padding:10px 14px;margin:10px 0;font-size:14px}
.review .meta{font-size:13px;color:#616161;margin-bottom:6px}
code{background:#eceff1;padding:1px 4px;border-radius:3px}
.legend span{padding:1px 6px;margin-right:8px}
figure{margin:16px 0;background:white;border:1px solid #ddd;padding:10px}
figure img{border:none;margin:0 auto}
figcaption{font-size:14px;color:#424242;margin-top:6px;border-top:1px solid #eee;padding-top:6px}
"""


def table(headers, rows, num_cols=(), best_row=None):
    h = "".join(f"<th>{x}</th>" for x in headers)
    body = []
    for i, r in enumerate(rows):
        cls = ' class="best"' if i == best_row else ""
        cells = "".join(f'<td class="n">{c}</td>' if j in num_cols else f"<td>{c}</td>"
                        for j, c in enumerate(r))
        body.append(f"<tr{cls}>{cells}</tr>")
    return f"<table><tr>{h}</tr>{''.join(body)}</table>"


_FIGNO = [0]


def fig(path, title, read="", see=""):
    """Attēls ar numuru, virsrakstu un komentāru: kā lasīt un ko redzam."""
    _FIGNO[0] += 1
    cap = f"<b>{_FIGNO[0]}. attēls. {title}.</b>"
    if read:
        cap += f" <i>Kā lasīt:</i> {read}"
    if see:
        cap += f"<br><i>Ko redzam:</i> {see}"
    return (f'<figure><a href="{path}"><img src="{path}" alt="{html.escape(title)}"></a>'
            f"<figcaption>{cap}</figcaption></figure>")


def img(path, alt=""):
    return f'<img src="{path}" alt="{html.escape(alt)}">'


# ------------------------------------------------------------ galvenā daļa

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predict", action="store_true", help="interaktīva pārbaude")
    args = ap.parse_args()

    t_start = time.perf_counter()
    tr_raw, tr_y, te_raw, te_y = get_imdb_data()
    tr_y, te_y = np.asarray(tr_y), np.asarray(te_y)
    print("Tīra tekstus...")
    tr_clean = [clean(t) for t in tr_raw]
    te_clean = [clean(t) for t in te_raw]

    if args.predict:
        cfg = FINAL_CANDIDATES[0][1]
        vec = make_vec(**cfg["vec"])
        clf = make_clf(cfg["clf"], cfg["C"]).fit(vec.fit_transform(tr_clean), tr_y)
        print("Ieraksti atsauksmi angliski (tukša rinda: beigt).")
        while True:
            s = input("> ").strip()
            if not s:
                break
            p = predict_text(s, vec, clf)
            lab = "POZITĪVA" if p >= 0.5 else "NEGATĪVA"
            print(f"  {lab}, pārliecība {max(p, 1 - p) * 100:.1f} % (P(poz) = {p:.3f})")
        return

    os.makedirs(REPORT_DIR, exist_ok=True)
    t_run = time.time()  # vecos attēlus izdzēš tikai beigās, lai atvērtā atskaite nesalūzt
    print("Kopīgās clean_text versija (eksperimentam)...")
    tr_shared = [shared_clean_text(t) for t in tr_raw]
    tr_norating = [strip_ratings(t) for t in tr_clean]
    te_norating = [strip_ratings(t) for t in te_clean]
    rating_share_tr = np.mean([bool(RATING_RE.search(t)) for t in tr_clean])
    te_has_rating = np.array([bool(RATING_RE.search(t)) for t in te_clean])

    # Validācijas sadalījums: 80 % treniņam, 20 % validācijai
    idx_tr, idx_va = train_test_split(np.arange(len(tr_y)), test_size=0.2,
                                      random_state=SEED, stratify=tr_y)

    def sub(lst, idx):
        return [lst[i] for i in idx]

    y_tr, y_va = tr_y[idx_tr], tr_y[idx_va]

    # ---------- 1. datu izpēte
    print("Datu izpēte...")
    img_overview, tr_lens = plot_data_overview(tr_raw, tr_y)
    img_zipf, vocab_size, hapax, top100 = plot_zipf(tr_clean)
    img_logodds = plot_log_odds(tr_clean, tr_y)
    img_logodds2 = plot_log_odds(tr_clean, tr_y, min_df=500)
    br_share = np.mean(["<br" in t for t in tr_raw])
    rng = np.random.RandomState(SEED)
    sample_idx = rng.choice(len(tr_raw), 4, replace=False)

    # ---------- 2. eksperimenti
    groups_out = []
    base_res = None
    all_rows = []
    for gname, gdesc, configs in EXPERIMENT_GROUPS:
        rows = []
        for name, cfg in configs:
            texts = texts_for(cfg, tr_clean, tr_raw, tr_shared, tr_norating)
            r = run_config(cfg, sub(texts, idx_tr), y_tr, sub(texts, idx_va), y_va)
            r["name"] = name
            rows.append(r)
            all_rows.append((gname, r))
            if cfg is BASE and base_res is None:
                base_res = r
            print(f"  [{gname}] {name}: acc {r['acc']:.4f}  f1 {r['f1']:.4f}  {r['seconds']:.1f}s")
        groups_out.append((gname, gdesc, rows))

    print("Gala kandidāti...")
    cand_rows = []
    for name, cfg in FINAL_CANDIDATES:
        r = run_config(cfg, sub(tr_clean, idx_tr), y_tr, sub(tr_clean, idx_va), y_va)
        r["name"] = name
        cand_rows.append(r)
        print(f"  {name}: acc {r['acc']:.4f}")
    best_i = int(np.argmax([r["acc"] for r in cand_rows]))
    final_name, final_cfg = FINAL_CANDIDATES[best_i]

    print("Regularizācija un mācīšanās līkne...")
    img_c, c_rows = plot_c_curve(sub(tr_clean, idx_tr), y_tr, sub(tr_clean, idx_va), y_va)
    img_lc, lc_sizes, lc_res = plot_learning_curve(sub(tr_clean, idx_tr), y_tr,
                                                   sub(tr_clean, idx_va), y_va)

    def row_of(group, name):
        for g, r in all_rows:
            if g == group and r["name"] == name:
                return r
        raise KeyError(name)

    steps = [
        ("Bez attīrīšanas", row_of("Teksta attīrīšana", "Bez attīrīšanas (neapstrādāts teksts)")["acc"]),
        ("Bāze: TF-IDF (1)", base_res["acc"]),
        ("+ bigrammas", row_of("N-grammas", "(1, 2) vārdi + pāri")["acc"]),
        ("+ sublinear, C=4", row_of("Klasifikatori", "Loģistiskā regresija")["acc"]),
        ("Gala: " + final_name.split(",")[0], cand_rows[best_i]["acc"]),
    ]
    img_progress = plot_progress(steps)
    group_imgs = [plot_group(g, rows, base_res["acc"]) for g, _, rows in groups_out]

    # ---------- 3. gala modelis testa kopā
    print("Gala modelis uz visa treniņa, testa kopa...")
    t0 = time.perf_counter()
    vec = make_vec(**final_cfg["vec"])
    Xtr = vec.fit_transform(tr_clean)
    Xte = vec.transform(te_clean)
    clf = make_clf(final_cfg["clf"], final_cfg.get("C", 1.0)).fit(Xtr, tr_y)
    final_train_s = time.perf_counter() - t0
    p = clf.predict_proba(Xte)[:, 1]
    pred = (p >= 0.5).astype(int)

    bvec = make_vec()
    bclf = make_clf("logreg").fit(bvec.fit_transform(tr_clean), tr_y)
    p_base = bclf.predict_proba(bvec.transform(te_clean))[:, 1]
    pred_base = (p_base >= 0.5).astype(int)

    m = {
        "acc": accuracy_score(te_y, pred), "f1": f1_score(te_y, pred),
        "prec": precision_score(te_y, pred), "rec": recall_score(te_y, pred),
        "auc": roc_auc_score(te_y, p),
        "acc_base": accuracy_score(te_y, pred_base), "f1_base": f1_score(te_y, pred_base),
        "auc_base": roc_auc_score(te_y, p_base),
    }
    ci = bootstrap_ci(te_y, pred)
    ci_base = bootstrap_ci(te_y, pred_base)
    n01, n10, mc_stat, mc_p = mcnemar(te_y, pred_base, pred)
    cm = confusion_matrix(te_y, pred)

    names = vec.get_feature_names_out()
    coef = np.asarray(clf.coef_).ravel()
    img_top = plot_top_features(names, coef, title="15 + 15 svarīgākās pazīmes (gala modelis)")
    img_top_bi = plot_top_features(names, coef, title="Tikai frāzes (2–3 vārdi)", only_ngrams=2)
    img_cm = plot_confusion(cm)
    img_roc = plot_roc_pr(te_y, p, p_base)
    img_th = plot_threshold(te_y, p)
    img_conf, conf_rows = plot_confidence(te_y, p)
    img_cal = plot_calibration(te_y, p, p_base)
    te_lens = np.array([len(t.split()) for t in te_raw])
    img_len, len_rows = plot_length(te_lens, te_y, pred)

    # Noliegumu ietekme: daļa atsauksmju ar daudz noliegumiem
    neg_re = re.compile(r"\b(not|no|never|n't|nothing|nobody|neither|nor)\b")
    neg_cnt = np.array([len(neg_re.findall(t)) / max(1, len(t.split())) * 100 for t in te_clean])
    neg_q = np.quantile(neg_cnt, [0, 0.25, 0.5, 0.75, 1])
    neg_rows = []
    for i in range(4):
        mm = (neg_cnt >= neg_q[i]) & ((neg_cnt < neg_q[i + 1]) if i < 3 else (neg_cnt <= neg_q[i + 1]))
        neg_rows.append((f"{num(neg_q[i], 1)}–{num(neg_q[i + 1], 1)}", int(mm.sum()),
                         (pred[mm] == te_y[mm]).mean(), (pred_base[mm] == te_y[mm]).mean()))

    # Vārdi, kuru nozīmi maina noliegums
    probe = ["good", "not good", "bad", "not bad", "funny", "not funny", "worth",
             "not worth", "recommend", "not recommend", "great", "not great",
             "disappointed", "not disappointed", "bother", "don't bother"]
    probe_rows = [(f"<code>{w}</code>", num(coef[vec.vocabulary_[w]], 2))
                  for w in probe if w in vec.vocabulary_]

    # Pārliecinātākās kļūdas
    wrong = np.where(pred != te_y)[0]
    conf = np.maximum(p, 1 - p)
    worst = wrong[np.argsort(-conf[wrong])]
    print("Pārliecinātākās kļūdas (testa indeksi):", worst[:10].tolist())

    # Teksta rentgens: 2 pareizi (poz/neg, pārliecināti) + 3 kļūdas
    right_pos = np.where((pred == 1) & (te_y == 1) & (te_lens < 120))[0]
    right_neg = np.where((pred == 0) & (te_y == 0) & (te_lens < 120))[0]
    xray_idx = [right_pos[np.argmax(p[right_pos])], right_neg[np.argmin(p[right_neg])]] + list(worst[:3])

    print("Vārdu mākoņi...")
    clouds = make_clouds(tr_clean, tr_y, names, coef, te_clean, te_y, pred, p)

    # Cik modelis balstās uz skaitliskiem vērtējumiem tekstā?
    p_norat = clf.predict_proba(vec.transform(te_norating))[:, 1]
    pred_norat = (p_norat >= 0.5).astype(int)
    hr = te_has_rating
    rating_rows = [
        ("Ar vērtējumu tekstā", int(hr.sum()), (pred[hr] == te_y[hr]).mean(), (pred_norat[hr] == te_y[hr]).mean()),
        ("Bez vērtējuma tekstā", int((~hr).sum()), (pred[~hr] == te_y[~hr]).mean(), (pred_norat[~hr] == te_y[~hr]).mean()),
        ("Visas", len(te_y), (pred == te_y).mean(), (pred_norat == te_y).mean()),
    ]

    my_rows = []
    for s in MY_REVIEWS:
        pp = predict_text(s, vec, clf)
        my_rows.append((html.escape(s), "pozitīva" if pp >= .5 else "negatīva",
                        num(pp, 3), xray_html(clean(s), vec, coef)))

    total_s = time.perf_counter() - t_start

    results = {
        "final_model": final_name, "test": m, "ci95": list(ci), "ci95_base": list(ci_base),
        "mcnemar": {"base_right_final_wrong": n01, "base_wrong_final_right": n10, "p": mc_p},
        "confusion_matrix": cm.tolist(),
        "experiments": [{"group": g, **{k: v for k, v in r.items()}} for g, r in all_rows],
        "final_candidates": cand_rows,
        "worst_errors_test_idx": worst[:10].tolist(),
    }
    with open(os.path.join(REPORT_DIR, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1, default=float)

    # ---------- HTML
    H = []
    a = H.append
    a(f"<!DOCTYPE html><html lang='lv'><head><meta charset='utf-8'>"
      f"<title>IMDB sentimenta analīze: Eduards</title><style>{CSS}</style></head><body>")
    a("<h1>IMDB filmu atsauksmju sentimenta analīze</h1>")
    a(f"<p class='sub'>Eduards · ģenerēts {time.strftime('%Y-%m-%d %H:%M')} ar "
      f"<code>analize.py</code> · darbības laiks {total_s / 60:.1f} min".replace(".", ",") + "</p>")

    a("<div class='kpi'>"
      f"<div>Testa accuracy<b>{pct(m['acc'])}</b></div>"
      f"<div>Testa F1<b>{pct(m['f1'])}</b></div>"
      f"<div>ROC AUC<b>{num(m['auc'], 4)}</b></div>"
      f"<div>Bāzes modelis<b>{pct(m['acc_base'])}</b></div>"
      f"<div>Uzlabojums<b>+{num((m['acc'] - m['acc_base']) * 100, 2)} pp</b></div>"
      f"<div>Pazīmju skaits<b>{len(names):,}</b></div></div>".replace(",", " ", 0))

    toc = [("kopsavilkums", "Kopsavilkums"), ("dati", "Datu izpēte"), ("tirisana", "Teksta attīrīšana"),
           ("eksperimenti", "Eksperimenti"), ("regularizacija", "Regularizācija un datu apjoms"),
           ("gala", "Gala modelis testa kopā"), ("svari", "Ko modelis iemācījies"),
           ("diagnostika", "Diagnostika: ROC, slieksnis, kalibrācija"),
           ("kludas", "Kļūdu analīze"), ("makoni", "Vārdu mākoņi"), ("rentgens", "Teksta rentgens"),
           ("manas", "Manas atsauksmes"), ("secinajumi", "Secinājumi"), ("metode", "Metode un palaišana")]
    a("<div class='toc'><b>Saturs</b><ol>" +
      "".join(f"<li><a href='#{k}'>{v}</a></li>" for k, v in toc) + "</ol></div>")

    # 1. kopsavilkums
    a("<h2 id='kopsavilkums'>1. Kopsavilkums</h2>")
    a(f"<p>Uzdevums: pēc angliskas filmas atsauksmes teksta noteikt, vai tā ir pozitīva vai negatīva. "
      f"Datu kopā ir 25 000 treniņa un 25 000 testa atsauksmju, klases ir līdzsvarotas.</p>"
      f"<p>Bāzes modelis (TF-IDF ar atsevišķiem vārdiem + loģistiskā regresija) testa kopā sasniedz "
      f"<b>{pct(m['acc_base'])}</b>. Labākais modelis pēc validācijas ir <b>{html.escape(final_name)}</b>: "
      f"testā <b>{pct(m['acc'])}</b> (95 % bootstrap intervāls {pct(ci[0])} – {pct(ci[1])}), "
      f"F1 {pct(m['f1'])}. Uzlabojums ir statistiski nozīmīgs (McNemar p = {mc_p:.1e}).</p>")
    a("<p>Lielāko ieguvumu dod <b>frāzes</b> (bigrammas: modelis redz „not worth” un „well worth” kā "
      "atsevišķas pazīmes), <b>vājāka regularizācija</b> un <b>NB-LogReg</b> svari, kas apvieno Naive "
      "Bayes un loģistisko regresiju. Stop-vārdu saraksts <code>english</code> pasliktina rezultātu, jo "
      "izmet noliegumus. Interesants atradums: modeļa stiprākās pazīmes ir autoru pašu ierakstītie "
      "vērtējumi (<i>7/10, 4/10</i>). Pārliecinātākās kļūdas lielākoties ir atsauksmes, kurās teksts un "
      "autora vērtējums nesaskan (jaukts vērtējums, ironija vai marķējuma troksnis datos).</p>")
    a(fig(img_progress, "Ceļš no bāzes modeļa līdz gala modelim",
          "katrs stabiņš ir viena konfigurācija validācijas kopā; pelēks ir neapstrādāts teksts, zaļš gala modelis.",
          "katrs solis dod ~0,3–1 procentpunktu; kopā ≈ 3 pp. Lielākais vienas izmaiņas lēciens ir NB-LogReg."))

    # 2. dati
    a("<h2 id='dati'>2. Datu izpēte</h2>")
    a(f"<p>Mediānais garums ir {int(np.median(tr_lens))} vārdi, garākā atsauksme {tr_lens.max()} vārdi. "
      f"Pozitīvās atsauksmes ir nedaudz garākas (mediāna {int(np.median(tr_lens[tr_y == 1]))} pret "
      f"{int(np.median(tr_lens[tr_y == 0]))}), bet sadalījumi lielā mērā pārklājas, tāpēc garums "
      f"vien klasi nenosaka. {pct(br_share, 0)} atsauksmju satur HTML tagu <code>&lt;br /&gt;</code>.</p>")
    a(fig(img_overview, "Atsauksmju garums un klašu līdzsvars",
          "kreisajā pusē garumu histogramma (log skala), zaļā pozitīvās, sarkanā negatīvās; labajā klašu skaits.",
          "klases ir tieši līdzsvarotas (12 500 + 12 500), tāpēc accuracy ir godīga metrika un slieksnis "
          "0,5 ir dabisks. Garumu sadalījumi gandrīz sakrīt: no garuma klasi uzminēt nevar."))
    a(f"<p>Vārdnīcā ir {vocab_size:,} dažādu vārdu".replace(",", " ") +
      f"; {hapax:,} no tiem sastopami tikai vienu reizi".replace(",", " ") +
      f". 100 biežākie vārdi veido {pct(top100, 0)} no visa teksta. Tas ir tipisks Cipfa sadalījums: "
      f"daži vārdi ir ļoti bieži (the, and, a), bet lielākā daļa ir reti. Tāpēc <code>min_df</code> "
      f"un <code>max_features</code> var izmest daudz pazīmju, gandrīz nezaudējot informāciju.</p>")
    a(fig(img_zipf, "Vārdu biežums pret rangu (log–log)",
          "x ass ir vārda vieta biežuma sarakstā, y ass cik reizes tas sastopams; pelēkā līnija ir 1/rangs.",
          "gandrīz taisna līnija: Cipfa likums. Pāris simti vārdu veido lielāko daļu teksta, bet garā "
          "„aste” ir desmitiem tūkstošu retu vārdu, kas modelim dod maz un aizņem atmiņu."))
    a("<p>Pirms jebkura modeļa var salīdzināt, cik bieži vārds parādās katrā klasē (log izredžu "
      "attiecība, log((pozitīvo biežums) / (negatīvo biežums))).</p>")
    a(fig(img_logodds, "Raksturīgākie vārdi, ja vārds ir vismaz 20 atsauksmēs",
          "garāks stabiņš nozīmē, ka vārds daudz biežāk ir vienā klasē nekā otrā.",
          "sarakstā dominē <b>īpašvārdi</b>: Uwe <i>Boll</i> un Steven <i>Seagal</i> (režisors un aktieris ar "
          "sliktu reputāciju), <i>manos, thunderbirds, beowulf</i> (filmas), <i>edie, antwone, gunga</i> "
          "(labi novērtētu filmu varoņi). IMDB datu kopā vienai filmai ir līdz 30 atsauksmēm, tāpēc "
          "filmas vārdi kļūst par „sentimenta vārdiem”. Testa kopā ir citas filmas, tāpēc šādas "
          "pazīmes nevispārinās."))
    a(fig(img_logodds2, "Tas pats, ja vārds ir vismaz 500 atsauksmēs",
          "tas pats grafiks, tikai ar augstu slieksni, lai paliek vispārīgi vārdi.",
          "tagad redzams īstais sentiments: <i>waste, worst, awful, horrible, poorly</i> pret "
          "<i>excellent, wonderful, superb, perfect, favorite</i>. Slieksnis <code>min_df</code> ir arī "
          "veids, kā modelim neļaut mācīties filmu nosaukumus."))

    # 3. tīrīšana
    a("<h2 id='tirisana'>3. Teksta attīrīšana</h2>")
    a("<p>Funkcija <code>clean()</code>: <code>html.unescape</code>, HTML tagu izmešana "
      "(<code>&lt;br /&gt;</code> → atstarpe), mazie burti, liekās atstarpes. Tokenizācijā apostrofi "
      "tiek saglabāti, tāpēc <i>don't</i> un <i>isn't</i> paliek viens vārds (sklearn noklusējuma "
      "šablons tos sadala <i>don</i> + <i>t</i> un <i>t</i> izmet).</p>")
    for i in sample_idx:
        lab = "pozitīva" if tr_y[i] else "negatīva"
        a(f"<div class='review'><div class='meta'>Treniņa #{i}, {lab}. Pirms:</div>"
          f"<code>{html.escape(tr_raw[i][:400])}…</code>"
          f"<div class='meta' style='margin-top:6px'>Pēc:</div>{html.escape(tr_clean[i][:400])}…</div>")

    # 4. eksperimenti
    a("<h2 id='eksperimenti'>4. Eksperimenti</h2>")
    a("<p>Visi eksperimenti trenēti uz 20 000 treniņa atsauksmēm un mērīti uz 5 000 validācijas "
      "atsauksmēm (stratificēts sadalījums, seed 42). Testa kopa eksperimentos netiek izmantota, lai "
      "parametri netiktu pielāgoti testam. Bāzes modelis: <code>TfidfVectorizer()</code> + "
      "<code>LogisticRegression(C=1)</code>.</p>")
    for k, ((gname, gdesc, rows), gimg) in enumerate(zip(groups_out, group_imgs), start=1):
        best = int(np.argmax([r["acc"] for r in rows]))
        a(f"<h3>4.{k}. {gname}</h3><p>{gdesc}</p>")
        a(table(["Variants", "Accuracy", "F1", "ROC AUC", "Pazīmes", "Laiks, s"],
                [(html.escape(r["name"]), pct(r["acc"]), pct(r["f1"]), num(r["auc"], 4),
                  f"{r['features']:,}".replace(",", " "), num(r["seconds"], 1)) for r in rows],
                num_cols=(1, 2, 3, 4, 5), best_row=best))
        a(fig(gimg, f"Eksperimenti: {gname.lower()}",
              "zilais stabiņš ir accuracy, gaišais F1, pārtrauktā līnija bāzes modelis; ass sākas nevis "
              "no 0, bet tuvu rezultātiem, lai atšķirības būtu redzamas.",
              GROUP_SEE.get(gname, "")))
        a(GROUP_NOTES.get(gname, ""))
    a("<h3>4.7. Gala modeļa izvēle</h3><p>Trīs spēcīgākās kombinācijas; gala modelis ir tā, kurai "
      "augstākā validācijas precizitāte (izvēle notiek automātiski).</p>")
    a(table(["Kandidāts", "Accuracy", "F1", "ROC AUC", "Pazīmes", "Laiks, s"],
            [(html.escape(r["name"]), pct(r["acc"]), pct(r["f1"]), num(r["auc"], 4),
              f"{r['features']:,}".replace(",", " "), num(r["seconds"], 1)) for r in cand_rows],
            num_cols=(1, 2, 3, 4, 5), best_row=best_i))

    # 5. regularizācija
    a("<h2 id='regularizacija'>5. Regularizācija un datu apjoms</h2>")
    a("<p>Parametrs <code>C</code> nosaka, cik stipri modelim aizliegts dot lielus svarus "
      "(C = 1/regularizācijas stiprums).</p>")
    a(fig(img_c, "Treniņa un validācijas precizitāte atkarībā no C",
          "pelēkā līnija ir treniņa kopa, zilā validācija; plaisa starp tām rāda, cik modelis iemācījies "
          "„no galvas”.",
          "ar mazu C modelis ir pārāk vienkāršs (abas līknes zemu). Ar C ≥ 8 treniņa kopa ir ≈ 100 %, "
          "bet validācija nekrīt, tikai izlīdzinās ap 91,2–91,4 %. Tekstā ar ļoti daudz retām pazīmēm "
          "lineārs modelis var „iegaumēt” treniņu un tomēr vispārināt; parasti pārmācīšanās būtu "
          "redzama kā validācijas kritums."))
    a(table(["C", "Treniņa acc.", "Validācijas acc."],
            [(c, pct(t), pct(v)) for c, t, v in c_rows], num_cols=(0, 1, 2)))
    a(fig(img_lc, "Mācīšanās līkne",
          "x ass ir treniņa atsauksmju skaits (log skala), y ass validācijas accuracy.",
          "ar 400 atsauksmēm visi modeļi ir 76–80 %, ar 20 000 85–91 %. Divkāršojot datus, ieguvums ir "
          "≈ 1–2 pp, un tas pamazām sarūk. Bigrammu modelis ir labāks jau no paša sākuma, Naive Bayes ar "
          "vārdu skaitiem šeit atpaliek visos izmēros. Līkne pie 20 000 vēl kāpj: vairāk datu palīdzētu."))
    a(table(["Treniņa atsauksmes"] + list(lc_res.keys()),
            [(f"{s:,}".replace(",", " "), *[pct(lc_res[k][i]) for k in lc_res]) for i, s in enumerate(lc_sizes)],
            num_cols=(0, 1, 2, 3)))

    # 6. gala modelis
    a("<h2 id='gala'>6. Gala modelis testa kopā</h2>")
    a(f"<p>Gala modelis <b>{html.escape(final_name)}</b> trenēts uz visām 25 000 treniņa atsauksmēm "
      f"({num(final_train_s, 1)} s) un vienreiz novērtēts uz 25 000 testa atsauksmēm.</p>")
    a(table(["Metrika", "Bāzes modelis", "Gala modelis"], [
        ("Accuracy", pct(m["acc_base"]), pct(m["acc"])),
        ("95 % bootstrap intervāls", f"{pct(ci_base[0])} – {pct(ci_base[1])}", f"{pct(ci[0])} – {pct(ci[1])}"),
        ("F1", pct(m["f1_base"]), pct(m["f1"])),
        ("Precision (pozitīvā)", pct(precision_score(te_y, pred_base)), pct(m["prec"])),
        ("Recall (pozitīvā)", pct(recall_score(te_y, pred_base)), pct(m["rec"])),
        ("ROC AUC", num(m["auc_base"], 4), num(m["auc"], 4)),
        ("Kļūdas", int((pred_base != te_y).sum()), int((pred != te_y).sum())),
    ], num_cols=(1, 2)))
    a(metrics_note(m, cm))
    a(f"<p><b>McNemar tests</b> salīdzina abus modeļus uz vienām un tām pašām atsauksmēm: bāzes modelis "
      f"pareizi, gala kļūdās: {n01}; bāzes kļūdās, gala pareizi: {n10}. χ² = {num(mc_stat, 1)}, "
      f"p = {mc_p:.1e}. Uzlabojums nav nejaušība.</p>")
    a(fig(img_cm, "Kļūdu matrica",
          "rindas ir patiesā klase, kolonnas modeļa prognoze; diagonāle ir pareizās atbildes.",
          "TN un TP ir gandrīz vienādi, FP un FN arī: modelis nav sašķiebts uz vienu klasi."))
    fp, fn = cm[0, 1], cm[1, 0]
    a(f"<p>Kļūdas ir gandrīz simetriskas: {fp} negatīvas atsauksmes atzītas par pozitīvām (FP) un {fn} "
      f"pozitīvas par negatīvām (FN). Modelim nav izteiktas tieksmes uz vienu klasi.</p>")

    # 7. svari
    a("<h2 id='svari'>7. Ko modelis iemācījies</h2>")
    a("<p>Lineārs modelis katrai pazīmei (vārdam vai frāzei) piešķir svaru. Atsauksmes vērtējums ir "
      "svērtā summa, un varbūtība ir <code>σ(summa)</code>. Pozitīvs svars velk uz pozitīvu klasi, "
      "negatīvs uz negatīvu.</p>")
    a(fig(img_top, "15 + 15 svarīgākās pazīmes",
          "zaļie stabiņi ir pazīmes ar lielāko pozitīvo svaru, sarkanie ar lielāko negatīvo.",
          "pirmajās vietās ir <b>autora vērtējums tekstā</b>: <i>4 10, 3 10, 2 10</i> un <i>7 10, 8 10, "
          "it a 9</i> (no „7/10”, „I give it a 9”). Tikai pēc tam nāk vārdi <i>unfunny, laughable, "
          "unwatchable</i> un <i>refreshing, excellently</i>. Pārsteigums ir <i>prom night</i> (filmas "
          "nosaukums) un <i>4 10</i> stiprāks par <i>1 10</i>: IMDB negatīvās ir ≤ 4, tāpēc 4/10 ir "
          "robeža, kas tieši nošķir klases."))
    a(f"<p>Skaitliski vērtējumi (7/10, 8 out of 10, 3 stars) ir {pct(rating_share_tr, 1)} treniņa "
      f"atsauksmju. Ja tos no testa teksta izņem, gala modeļa precizitāte mainās šādi:</p>")
    a(table(["Testa atsauksmes", "Skaits", "Ar vērtējumu tekstā", "Vērtējums izņemts"],
            [(n_, c, pct(a1), pct(a2)) for n_, c, a1, a2 in rating_rows], num_cols=(1, 2, 3)))
    a("<p>Atsauksmēs, kurās vērtējums ir, tas ir gandrīz „atbilde” (precizitāte ≈ 96 %); bez tā modelim "
      "jāvadās pēc vārdiem, un precizitāte nokrīt līdz līmenim, kāds ir pārējām atsauksmēm. Kopējā "
      "ietekme ir neliela (≈ 0,5 pp), jo vērtējumu ieraksta tikai ≈ 10 % autoru.</p>")
    a(fig(img_top_bi, "Tikai frāzes (2–3 vārdi)",
          "tas pats, tikai bigrammas un trigrammas.",
          "frāzes nes nozīmi, ko atsevišķi vārdi nenes: <i>not worth</i> pret <i>definitely worth, well "
          "worth</i>; <i>wanted to like</i> ir negatīva, lai gan satur „like”; <i>hours of my</i> ir no "
          "„two hours of my life I'll never get back”."))
    a("<p>Kā noliegums maina svaru (gala modelis):</p>")
    a(table(["Pazīme", "Svars"], probe_rows, num_cols=(1,)))
    a("<p><i>good</i> svars ir ≈ 0: vārds ir abās klasēs vienlīdz bieži („not good”, „good actors, but”). "
      "Visu informāciju nes frāze: <i>not good</i>, <i>not funny</i>, <i>not worth</i> ir stipri negatīvas. "
      "Turpretī <i>not bad</i> ir neitrāla, jo „not bad” raksta gan uzslavai, gan vājai filmai.</p>")

    # 8. diagnostika
    a("<h2 id='diagnostika'>8. Diagnostika: ROC, slieksnis, kalibrācija</h2>")
    a(fig(img_roc, "ROC un Precision–Recall līknes",
          "ROC: katrs punkts ir viens slieksnis; jo tuvāk augšējam kreisajam stūrim, jo labāk. AUC ir "
          "varbūtība, ka nejauši izvēlēta pozitīva atsauksme saņems augstāku vērtējumu nekā nejauši "
          "izvēlēta negatīva. PR: cik precīzas ir pozitīvās prognozes pie dažāda recall.",
          f"gala modeļa līkne visur ir virs bāzes; AUC {num(m['auc_base'], 4)} → {num(m['auc'], 4)}. "
          f"Ja gribam atrast 80 % pozitīvo, gala modeļa precision ir ≈ 95 %."))
    a(fig(img_th, "Sliekšņa ietekme",
          "x ass ir slieksnis, virs kura atsauksme ir pozitīva; trīs līknes ir accuracy, precision un recall.",
          "accuracy ir plakana 0,3–0,7 robežās ar maksimumu pie 0,5 (līdzsvarotas klases). Ja kļūdaini "
          "pozitīvs ir dārgāks (piemēram, surogātpasta filtrā), slieksni var pacelt, iegūstot lielāku "
          "precision uz recall rēķina."))
    a(fig(img_conf, "Pārliecības sadalījums un precizitāte pēc pārliecības",
          "kreisajā pusē P(pozitīva) histogramma (y ass log skalā), zils pareizās, sarkans kļūdas; "
          "labajā accuracy katrā pārliecības grupā.",
          "lielākā daļa prognožu ir pie 0 vai 1. Kļūdas ir visur, arī pie > 99 %. Grupā 99–100 % "
          "modelis kļūdās 1,3 % gadījumu, grupā 50–60 % tikai nedaudz labāk par monētu."))
    a(table(["Pārliecība", "Atsauksmes", "Accuracy"],
            [(lab, c, pct(acc) if c else "–") for lab, c, acc in conf_rows], num_cols=(1, 2)))
    a(fig(img_cal, "Kalibrācija",
          "atsauksmes sagrupētas pēc prognozētās varbūtības; y ass ir, cik no tām patiesi pozitīvas. "
          "Ideāli kalibrēts modelis ir uz diagonāles.",
          "<b>bāzes modelis ir par maz pārliecināts</b> (S forma: kad tas saka 30 %, patiesi pozitīvas "
          "ir tikai 16 %), jo stipra regularizācija (C = 1) saspiež varbūtības uz 0,5. <b>Gala modelis "
          "ir pārāk pārliecināts</b> galos: kad tas saka 4 %, patiesi pozitīvas ir ≈ 9 %; kad saka "
          "95 %, ≈ 90 %. Precizitāte ir augstāka, bet varbūtības skaitlim pilnībā ticēt nevar. "
          "Labot var ar <code>CalibratedClassifierCV</code>."))

    # 9. kļūdas
    a("<h2 id='kludas'>9. Kļūdu analīze</h2>")
    a("<h3>9.1. Garums</h3>")
    a(fig(img_len, "Precizitāte un pozitīvo daļa pēc garuma",
          "atsauksmes sadalītas 8 vienādās grupās pēc vārdu skaita.",
          "precizitāte praktiski nemainās (91,2–92,0 %): modelis vienlīdz labi strādā ar īsām un "
          "garām atsauksmēm. Pozitīvo daļa arī ir ap 50 % visās grupās."))
    a(table(["Vārdi", "Accuracy", "Pozitīvo daļa"],
            [(lab, pct(acc), pct(ps, 0)) for lab, acc, ps in len_rows], num_cols=(1, 2)))
    a("<p>RULES.md jautājums „vai garākas atsauksmes biežāk ir negatīvas”: nē, šajā datu kopā garums ar "
      "sentimentu gandrīz nav saistīts (tikai ļoti īsās ir nedaudz biežāk pozitīvas).</p>")
    a("<h3>9.2. Noliegumi</h3>")
    a("<p>Atsauksmes sadalītas četrās vienādās grupās pēc nolieguma vārdu (not, no, never, nothing, …) "
      "daļas uz 100 vārdiem.</p>")
    a(table(["Noliegumi uz 100 vārdiem", "Atsauksmes", "Gala modelis", "Bāzes modelis"],
            [(lab, n, pct(ag), pct(ab)) for lab, n, ag, ab in neg_rows], num_cols=(1, 2, 3)))
    a("<p>Bāzes modelim atsauksmes ar visvairāk noliegumiem ir grūtākās (87,6 %), gala modelim "
      "precizitāte ir gandrīz vienāda visās grupās. Lielākais uzlabojums (≈ 3,9 pp) ir tieši tur: "
      "frāzes ar noliegumiem modelis tagad saprot.</p>")
    a("<h3>9.3. Trīs pārliecinātākās kļūdas</h3>")
    for rank, i in enumerate(worst[:3], start=1):
        true = "pozitīva" if te_y[i] else "negatīva"
        a(f"<div class='review'><div class='meta'><b>{rank}. Testa #{i}</b>: patiesā klase <b>{true}</b>, "
          f"P(pozitīva) = {num(p[i], 3)}, {te_lens[i]} vārdi</div>"
          f"{html.escape(te_clean[i][:1500])}{'…' if len(te_clean[i]) > 1500 else ''}"
          f"<div class='note'>{ERROR_NOTES.get(int(i), 'Paskaidrojums vēl nav uzrakstīts.')}</div></div>")
    a("<h3>9.4. Nākamās 7 pārliecinātās kļūdas</h3>")
    a(table(["Testa #", "Patiesā", "P(poz)", "Sākums"],
            [(int(i), "poz." if te_y[i] else "neg.", num(p[i], 3), html.escape(te_clean[i][:180]) + "…")
             for i in worst[3:10]], num_cols=(0, 2)))
    a("<p>Kopīgie iemesli: (1) <b>teksts un vērtējums nesaskan</b>: autors kritizē, bet liek 7/10 "
      "(#23038: „terrible acting … 7/10”), vai slavē un liek 7/10, bet datu kopā atsauksme marķēta kā "
      "negatīva (#3757: „Highly Recommended: 7/10”, tas ir <b>marķējuma kļūda</b> datos); (2) sarkasms un "
      "ironija; (3) sižeta atstāsts ar negatīviem vārdiem par filmu, kas patika; (4) salīdzinājums ar "
      "citām filmām. Daļā „kļūdu” modelim faktiski ir taisnība. Vārdu maiss neredz teikuma struktūru, "
      "tāpēc pārējās ar lineāru modeli būtiski samazināt nevar.</p>")

    # 10. vārdu mākoņi
    a("<h2 id='makoni'>10. Vārdu mākoņi</h2>")
    a("<p>Seši mākoņi dažādos kontekstos: ko vienkārši skaitot redz cilvēks, ko atrod statistika un "
      "ko iemācījies modelis. Sarkans vienmēr nozīmē negatīvo pusi, zaļš pozitīvo.</p>")
    for cimg, ctitle, cread, csee in clouds:
        a(fig(cimg, ctitle, cread, csee))

    # 11. rentgens
    a("<h2 id='rentgens'>11. Teksta rentgens</h2>")
    a("<p class='legend'>Katrs vārds iekrāsots pēc tā ieguldījuma gala modeļa summā (vārda svars + puse no "
      "frāžu svariem, kurās tas ietilpst). <span style='background:rgba(46,125,50,.6)'>zaļš</span> velk "
      "uz pozitīvu, <span style='background:rgba(198,40,40,.6)'>sarkans</span> uz negatīvu. Uzvedot ar "
      "peli, redzams skaitlis.</p>")
    for i in xray_idx:
        true = "pozitīva" if te_y[i] else "negatīva"
        ok = "pareizi" if pred[i] == te_y[i] else "KĻŪDA"
        a(f"<div class='review'><div class='meta'>Testa #{i}: patiesā {true}, P(poz) = {num(p[i], 3)}, "
          f"<b>{ok}</b></div>{xray_html(te_clean[i], vec, coef)}</div>")

    # 11. manas atsauksmes
    a("<h2 id='manas'>12. Manas atsauksmes (interaktīvā pārbaude)</h2>")
    a("<p>Paša izdomāti teikumi, lai pārbaudītu noliegumus, sarkasmu, jauktu vērtējumu un žanra "
      "aprakstu. Tos pašus var ierakstīt ar <code>python analize.py --predict</code>.</p>")
    a(table(["Teksts", "Prognoze", "P(poz)", "Rentgens"], my_rows, num_cols=(2,)))
    a(MY_NOTES)

    # 12. secinājumi
    a("<h2 id='secinajumi'>13. Secinājumi</h2><ol>")
    for s in conclusions(groups_out, m, final_name, base_res):
        a(f"<li>{s}</li>")
    a("</ol>")

    # 13. metode
    a("<h2 id='metode'>14. Metode un palaišana</h2>")
    a("<ul><li>Dati: <code>imdb/load_data.py</code> (Hugging Face <code>stanfordnlp/imdb</code>), "
      "saglabāti <code>imdb/data/imdb.parquet</code>, repozitorijā netiek likti.</li>"
      "<li>Validācija: 20 % no treniņa kopas, stratificēti, seed 42. Testa kopa tikai gala modelim.</li>"
      "<li>Bootstrap: 2000 atkārtojumi testa kopai. McNemar tests ar nepārtrauktības korekciju.</li>"
      "<li>NB-LogReg: binārās pazīmes pareizinātas ar Naive Bayes log-attiecību r = log(p/q), tad "
      "loģistiskā regresija (Wang &amp; Manning, 2012, „Baselines and Bigrams”).</li>"
      "<li>Bibliotēkas: scikit-learn, numpy, scipy, matplotlib, pandas, wordcloud.</li>"
      "<li>Lietotne: <code>python app.py</code> (atsauksmju vērtētājs ar IMDB filmu sarakstu).</li>"
      "<li>Palaišana: <code>python analize.py</code> (visa atskaite, dažas minūtes), "
      "<code>python analize.py --predict</code> (savas atsauksmes konsolē). Attēli ir PNG faili mapē "
      "<code>report/</code> blakus šim failam; uzklikšķinot attēls atveras pilnā izmērā.</li></ul>")
    a("</body></html>")

    out = os.path.join(REPORT_DIR, "report.html")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(H))
    for f in os.listdir(REPORT_DIR):  # attēli no iepriekšējām palaišanām
        fp = os.path.join(REPORT_DIR, f)
        if f.endswith(".png") and os.path.getmtime(fp) < t_run - 1:
            os.remove(fp)
    print(f"Atskaite: {out}  ({total_s / 60:.1f} min)")
    print(f"Tests: acc {m['acc']:.4f}, f1 {m['f1']:.4f}, bāze {m['acc_base']:.4f}")


def metrics_note(m, cm):
    """Skaidrojums: kā atšķiras accuracy un F1 (ar šī modeļa skaitļiem)."""
    tn, fp, fn, tp = (int(x) for x in cm.ravel())
    return (
        "<div class='note'><b>Accuracy un F1: kā tie atšķiras?</b>"
        "<ul>"
        "<li><b>Accuracy</b> = (TP + TN) / visas: pareizo atbilžu daļa. Abas klases skaitās vienādi.</li>"
        "<li><b>Precision</b> = TP / (TP + FP): cik no atsauksmēm, ko modelis nosauca par pozitīvām, "
        "tiešām ir pozitīvas.</li>"
        "<li><b>Recall</b> = TP / (TP + FN): cik no visām pozitīvajām modelis atrada.</li>"
        "<li><b>F1</b> = 2 · P · R / (P + R): precision un recall harmoniskais vidējais. Tas skatās tikai "
        "uz vienu (pozitīvo) klasi, TN to neietekmē, un tas ir zems, ja kaut viens no abiem ir zems.</li>"
        "</ul>"
        f"<p>Šeit TP = {tp}, TN = {tn}, FP = {fp}, FN = {fn}: accuracy {pct(m['acc'])}, precision "
        f"{pct(m['prec'])}, recall {pct(m['rec'])}, F1 {pct(m['f1'])}. Abi skaitļi gandrīz sakrīt, jo "
        "klases ir līdzsvarotas (12 500 + 12 500) un kļūdas simetriskas (FP ≈ FN).</p>"
        "<p>Atšķirība parādās nelīdzsvarotās klasēs. Ja 95 % e-pastu nav surogātpasts, modelis, kas "
        "vienmēr saka „nav surogātpasts”, iegūst accuracy 95 %, bet F1 surogātpasta klasei ir 0, jo tas "
        "neatrod nevienu. Tad F1 ir godīgāka metrika.</p></div>"
    )


def conclusions(groups_out, m, final_name, base_res):
    g = {name: {r["name"]: r for r in rows} for name, _, rows in groups_out}
    raw = g["Teksta attīrīšana"]["Bez attīrīšanas (neapstrādāts teksts)"]["acc"]
    base = base_res["acc"]
    norat = g["Teksta attīrīšana"]["Attīrīts, bet skaitliskie vērtējumi (7/10 u. c.) izņemti"]["acc"]
    bi = g["N-grammas"]["(1, 2) vārdi + pāri"]["acc"]
    tri = g["N-grammas"]["(1, 3) + trijnieki"]["acc"]
    sw = g["Stop-vārdi"]["stop_words='english'"]["acc"]
    nosw = g["Stop-vārdi"]["Bez stop-vārdiem (bāze, 1–2)"]["acc"]
    keep = g["Stop-vārdi"]["english, bet noliegumi paturēti"]["acc"]
    mnb = g["Klasifikatori"]["Multinomial Naive Bayes"]["acc"]
    lr = g["Klasifikatori"]["Loģistiskā regresija"]["acc"]
    nblr = g["Klasifikatori"]["NB-LogReg (binārs 1–3, NB svari)"]["acc"]
    mf5 = g["Vārdnīcas izmērs"]["max_features = 5 000"]["acc"]
    mf50 = g["Vārdnīcas izmērs"]["max_features = 50 000"]["acc"]
    md1 = g["Vārdnīcas izmērs"]["bez ierobežojuma, min_df = 1"]["acc"]
    sh = g["Teksta attīrīšana"]["Kopīgā load_data.clean_text (ar atslēgvārdu marķieriem)"]["acc"]

    def d(x, y):
        v = (x - y) * 100
        return ("+" if v >= 0 else "") + num(v, 2)

    return [
        f"HTML tagu izmešana dod {d(base, raw)} pp: neliels, bet stabils ieguvums, jo <i>br</i> vairs "
        f"nesadala frāzes („bad br br the acting”).",
        f"Bigrammas dod {d(bi, base)} pp pret bāzi. Trigrammas ar TF-IDF un C = 1 dod mazāk nekā "
        f"bigrammas ({d(tri, bi)} pp): pazīmju kļūst ļoti daudz, un stipra regularizācija tās „nogriež”. "
        f"Ar NB svariem un vājāku regularizāciju trigrammas jau palīdz.",
        f"Stop-vārdu saraksts <code>english</code> pasliktina rezultātu ({d(sw, nosw)} pp), jo izmet "
        f"<i>not, no, never, nothing</i>. Ja noliegumus patur, rezultāts ir tāds pats kā bez stop-vārdu "
        f"izmešanas ({d(keep, nosw)} pp), bet pazīmju ir mazāk.",
        f"Vārdnīca: 5 000 pazīmes dod {d(mf5, mf50)} pp pret 50 000. Pilna vārdnīca ar visiem retajiem "
        f"vārdiem (min_df = 1) ir sliktāka nekā 50 000 ({d(md1, mf50)} pp): reti vārdi un īpašvārdi rada troksni.",
        f"Ar vienādām pazīmēm loģistiskā regresija pārspēj Naive Bayes par {d(lr, mnb)} pp, jo mācās "
        f"svarus visiem vārdiem kopā. NB-LogReg (NB log-attiecība + regresija) ir labākais: {d(nblr, lr)} pp "
        f"virs regresijas.",
        f"Modeļa stiprākās pazīmes ir autoru ierakstītie vērtējumi (<i>7/10, 4/10</i>). Ja tos izņem no "
        f"teksta, bāzes modelis validācijā mainās par {d(norat, base)} pp. Tas ir „noplūdes” paraugs: "
        f"pazīme, kas ir gandrīz pati atbilde. Šeit tā ir likumīga (vērtējums ir daļa no teksta), bet "
        f"jāzina, ka modelis to izmanto.",
        f"Kopīgajā <code>load_data.clean_text</code> ar roku pievienotie atslēgvārdu marķieri dod "
        f"{d(sh, base)} pp: neliels ieguvums, jo modelis šos vārdus jau pats atrod datos. Labāk uzlabot "
        f"pazīmes (frāzes, svari) nekā rakstīt sarakstus ar roku.",
        f"Gala modelis ({html.escape(final_name)}) testā sasniedz {pct(m['acc'])}, virs uzdevuma mērķa "
        f"88–90 %. Pārliecinātākās kļūdas bieži ir atsauksmes, kurās teksts un vērtējums nesaskan, vai "
        f"marķējuma kļūdas datos. Pārējās prasa izpratni par teikuma struktūru (ironija, jaukti vērtējumi), "
        f"ko vārdu maisa modelis nedod; nākamais solis būtu transformeris (piemēram, DistilBERT ≈ 93 %).",
    ]


GROUP_NOTES = {
    "Teksta attīrīšana": "<p>Neapstrādātā tekstā <code>&lt;br /&gt;</code> kļūst par vārdu <i>br</i>. "
                         "Kopīgā <code>load_data.clean_text</code> pievieno ar roku izvēlētu atslēgvārdu "
                         "marķierus (<code>__negative_bad__</code> u. c.): tā ir ar roku rakstīta "
                         "pazīmju inženierija, kuru salīdzinu ar tīru datu pieeju. Pēdējā rindā no "
                         "teksta izņemti autoru vērtējumi (7/10, 8 out of 10, 3 stars).</p>",
    "Vektorizācija": "<p><code>sublinear_tf</code> aizstāj vārda skaitu tf ar 1 + log(tf): desmit reizes "
                     "atkārtots „bad” nav desmit reizes svarīgāks par vienu.</p>",
    "Klasifikatori": "<p>NB-LogReg: katrai pazīmei vispirms aprēķina Naive Bayes log-attiecību "
                     "r = log(P(vārds | poz) / P(vārds | neg)), pazīmes pareizina ar r, un tad trenē "
                     "loģistisko regresiju. NB dod labu sākotnējo „virzienu”, regresija to precizē.</p>",
}

GROUP_SEE = {
    "Teksta attīrīšana": "attīrīšana dod ≈ +0,3 pp. Vērtējumu izņemšana samazina precizitāti: modelis tos "
                         "izmanto. Ar roku rakstītie marķieri dod nelielu plusu.",
    "Vektorizācija": "TF-IDF ir labāks par vienkāršu skaitu; binārs (ir / nav) ir tuvu TF-IDF. Sublinear "
                     "TF dod vēl nedaudz.",
    "N-grammas": "bigrammas (1, 2) ir labākās. Tikai pāri (2, 2) ir sliktāki par atsevišķiem vārdiem, "
                 "trijnieki ar C = 1 nepalīdz, burtu n-grammas ir lēnas un nepārspēj vārdus.",
    "Vārdnīcas izmērs": "ar 1 000 pazīmēm 85 %, ar 20 000 jau 89,5 %; tālāk praktiski nemainās. Pilna "
                        "vārdnīca ar min_df = 1 ir sliktāka nekā ierobežota: reti vārdi ir troksnis.",
    "Stop-vārdi": "stop_words='english' ir vienīgais variants, kas pasliktina rezultātu; paturot "
                  "noliegumus, rezultāts atgriežas.",
    "Klasifikatori": "abi Naive Bayes ir ≈ 88 %, lineārie modeļi (LogReg, SVM, SGD) ≈ 90,6–90,9 %, "
                     "NB-LogReg ≈ 91,8 %. Atšķirību starp LogReg, SVM un SGD nosaka pazīmes, nevis algoritms.",
}

# Paskaidrojumi trim pārliecinātākajām kļūdām (testa indekss -> teksts).
# Uzrakstīti pēc atsauksmju izlasīšanas.
ERROR_NOTES = {
    15093: "<b>Teksts un vērtējums nesaskan.</b> Atsauksme par „2001: A Space Odyssey” lielāko daļu "
           "laika kritizē: <i>moronic, sleep, atrocious, very boring, outdated</i>. Tikai beigās autors "
           "atzīst, ka „the first act and the third acts are strong” un filma „should spark some "
           "thought”. Vērtējums ir ≥ 7/10, bet vārdu ziņā teksts ir negatīvs. Vārdu maiss neredz, ka "
           "galvenā doma ir beigās, un kritika ir par detaļām.",
    24769: "<b>Ironija un jaukts vērtējums.</b> „Queen of the Damned”: autors ironizē („reading the book "
           "is cheaper … better for your health”), uzskaita <i>annoying, low budget, cheesy, mediocre, "
           "fails, garbage</i>, bet uzslavē mūziku un Aaliyah un beigās to sauc par „legitimate … "
           "addition”. Pozitīvais vērtējums ir izteikts netieši, bet negatīvie vārdi ir tieši.",
    15208: "<b>Visticamāk, marķējuma troksnis.</b> Atsauksme ir skaidri negatīva: <i>such a "
           "disappointment, pretty insulting, ridiculous, acting was pretty horrible, ruined all the "
           "rest</i>. Vienīgie plusi ir tehniskā izpilde un mūzika. Ja autors tomēr lika ≥ 7/10, teksts "
           "to neatspoguļo. Šeit modelim (P(poz) ≈ 0) faktiski ir taisnība.",
}

MY_NOTES = ("<p><b>Ko rāda manas atsauksmes.</b> Vienkāršie gadījumi ir pareizi un ar augstu pārliecību. "
            "„Oh great … Brilliant” (sarkasms) modelis atpazīst kā negatīvu, bet ne sarkasma dēļ: frāze "
            "„two hours of my life … never get back” ir stipri negatīva. <b>„not bad at all”</b> ir "
            "negatīva (P ≈ 0,3): frāze <i>not bad</i> ir neitrāla, un <i>bad</i> paliek negatīvs. "
            "<b>„The worst thing about this film is that it ends”</b> (uzslava) ir negatīva, jo vārdu "
            "maiss redz tikai <i>worst</i>. Šausmu filmas apraksts bez vērtējuma (blood, murder) ir "
            "nobīdīts uz negatīvo pusi: žanra vārdi negatīvajās ir biežāki. „Mediocre.” ir tuvu 0,5, "
            "jo viens vārds dod maz informācijas.</p>")

if __name__ == "__main__":
    main()
