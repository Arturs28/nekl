"""Atsauksmju vērtētājs: grafiska lietotne ar gala modeli no analize.py.

Palaišana:  python app.py

Iespējas:
  * ieraksti vai ielīmē atsauksmi angliski un nospied "Novērtēt";
  * vārdi tiek iekrāsoti pēc ieguldījuma (zaļš = pozitīvs, sarkans = negatīvs);
  * izvēlies filmu un ielādē tās atsauksmes no IMDB lapas; salīdzini modeļa
    prognozi ar autora vērtējumu (≥ 7/10 pozitīva, ≤ 4/10 negatīva);
  * ja IMDB ielādi bloķē, poga "Atvērt IMDB" atver lapu pārlūkā, atsauksmi
    var nokopēt un ielīmēt;
  * "Nejauša testa atsauksme" paņem atsauksmi no IMDB datu kopas testa daļas.

Pirmajā palaišanā modelis tiek uztrenēts (~1 min) un saglabāts failā
imdb/data/eduards_model.pkl (mape data/ Git ir ignorēta).
"""

import html
import json
import os
import pickle
import queue
import random
import re
import threading
import tkinter as tk
import urllib.request
import webbrowser
from tkinter import messagebox, ttk

import numpy as np

import analize as A

MODEL_PATH = os.path.join(os.path.dirname(A.HERE), "data", "eduards_model.pkl")
RESULTS = os.path.join(A.REPORT_DIR, "results.json")

FILMS = [
    ("The Shawshank Redemption (1994)", "tt0111161"),
    ("The Godfather (1972)", "tt0068646"),
    ("The Dark Knight (2008)", "tt0468569"),
    ("Inception (2010)", "tt1375666"),
    ("Forrest Gump (1994)", "tt0109830"),
    ("The Matrix (1999)", "tt0133093"),
    ("Interstellar (2014)", "tt0816692"),
    ("Titanic (1997)", "tt0120338"),
    ("Avatar (2009)", "tt0499549"),
    ("Twilight (2008)", "tt1099212"),
    ("Batman & Robin (1997)", "tt0118688"),
    ("Catwoman (2004)", "tt0327554"),
    ("Battlefield Earth (2000)", "tt0185183"),
    ("Disaster Movie (2008)", "tt1213644"),
    ("The Room (2003)", "tt0368226"),
]

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/131.0 Safari/537.36")


# ------------------------------------------------------------ modelis

def final_config():
    """Gala modeļa konfigurācija, ko izvēlējās analize.py (vai pirmais kandidāts)."""
    name = A.FINAL_CANDIDATES[0][0]
    if os.path.exists(RESULTS):
        with open(RESULTS, encoding="utf-8") as f:
            name = json.load(f).get("final_model", name)
    for n, cfg in A.FINAL_CANDIDATES:
        if n == name:
            return n, cfg
    return A.FINAL_CANDIDATES[0]


def load_or_train(status):
    name, cfg = final_config()
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, "rb") as f:
            saved = pickle.load(f)
        if saved.get("name") == name:
            return saved
    status(f"Trenē modeli: {name} ...")
    tr_raw, tr_y, te_raw, te_y = A.get_imdb_data()
    tr = [A.clean(t) for t in tr_raw]
    vec = A.make_vec(**cfg["vec"])
    clf = A.make_clf(cfg["clf"], cfg.get("C", 1.0)).fit(vec.fit_transform(tr), np.asarray(tr_y))
    rng = random.Random(A.SEED)
    sample = rng.sample(range(len(te_raw)), 300)
    saved = {"name": name, "vec": vec, "clf": clf,
             "samples": [(te_raw[i], int(te_y[i])) for i in sample]}
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(saved, f)
    return saved


# ------------------------------------------------------------ IMDB

def fetch(url):
    req = urllib.request.Request(url, headers={"User-Agent": UA,
                                               "Accept-Language": "en-US,en;q=0.9"})
    with urllib.request.urlopen(req, timeout=15) as r:
        if r.status != 200:
            raise RuntimeError(f"HTTP {r.status}")
        body = r.read().decode("utf-8", errors="replace")
    if not body.strip():
        raise RuntimeError("tukša atbilde (IMDB, visticamāk, bloķē automātisku ielādi)")
    return body


def _walk(obj):
    if isinstance(obj, dict):
        yield obj
        for v in obj.values():
            yield from _walk(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _walk(v)


def _text(v):
    if isinstance(v, str):
        return v
    if isinstance(v, dict):
        for k in ("plainText", "plaidHtml", "originalText", "text", "value"):
            if k in v:
                return _text(v[k])
    return ""


def parse_reviews(page):
    """Atsauksmes no IMDB lapas: Next.js dati (__NEXT_DATA__) vai JSON-LD."""
    out, seen = [], set()
    m = re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', page, re.S)
    if m:
        data = json.loads(m.group(1))
        for d in _walk(data):
            body = _text(d.get("reviewText") or d.get("text") or "") if (
                "reviewText" in d or ("authorRating" in d and "text" in d)) else ""
            if len(body) < 40 or body in seen:
                continue
            seen.add(body)
            title = _text(d.get("reviewSummary") or d.get("summary") or "")
            out.append({"title": title, "text": body, "rating": d.get("authorRating")})
    for m in re.finditer(r'<script type="application/ld\+json">(.*?)</script>', page, re.S):
        try:
            data = json.loads(m.group(1))
        except ValueError:
            continue
        for d in _walk(data):
            if d.get("@type") == "Review" and d.get("reviewBody") and d["reviewBody"] not in seen:
                seen.add(d["reviewBody"])
                rating = (d.get("reviewRating") or {}).get("ratingValue")
                out.append({"title": d.get("name", ""), "text": d["reviewBody"],
                            "rating": int(rating) if str(rating).isdigit() else None})
    for r in out:
        r["text"] = html.unescape(re.sub(r"<br\s*/?>", "\n", r["text"]))
    return out


def imdb_id(s):
    m = re.search(r"tt\d{5,9}", s)
    return m.group(0) if m else None


def load_imdb_reviews(tid):
    errors = []
    for url in (f"https://www.imdb.com/title/{tid}/reviews/",
                f"https://www.imdb.com/title/{tid}/"):
        try:
            revs = parse_reviews(fetch(url))
            if revs:
                return revs
            errors.append(f"{url}: atsauksmes lapā neatradu")
        except Exception as e:  # noqa: BLE001 - parādām lietotājam
            errors.append(f"{url}: {e}")
    raise RuntimeError("\n".join(errors))


# ------------------------------------------------------------ lietotne

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Atsauksmju vērtētājs (IMDB sentiments)")
        self.geometry("1150x720")
        self.model = None
        self.reviews = []
        self._jobs = queue.Queue()  # fona pavedieni šeit liek funkcijas, ko izpilda Tk pavediens
        self._build()
        self._poll()
        threading.Thread(target=self._load_model, daemon=True).start()

    def _poll(self):
        """Tk drīkst mainīt tikai galvenais pavediens: izpilda rindā ieliktos darbus."""
        try:
            while True:
                self._jobs.get_nowait()()
        except queue.Empty:
            pass
        self.after(100, self._poll)

    def ui(self, fn):
        """Izsauc fn galvenajā pavedienā (drīkst izsaukt no jebkura pavediena)."""
        self._jobs.put(fn)

    # --- izkārtojums
    def _build(self):
        top = ttk.Frame(self, padding=8)
        top.pack(fill="x")
        ttk.Label(top, text="Filma:").pack(side="left")
        self.film = ttk.Combobox(top, width=38, values=[f[0] for f in FILMS])
        self.film.current(0)
        self.film.pack(side="left", padx=4)
        ttk.Label(top, text="vai IMDB saite / ID:").pack(side="left", padx=(10, 0))
        self.url = ttk.Entry(top, width=30)
        self.url.pack(side="left", padx=4)
        ttk.Button(top, text="Ielādēt atsauksmes", command=self.on_load).pack(side="left", padx=4)
        ttk.Button(top, text="Atvērt IMDB", command=self.on_open).pack(side="left", padx=4)
        ttk.Button(top, text="Nejauša testa atsauksme", command=self.on_random).pack(side="right")

        body = ttk.PanedWindow(self, orient="horizontal")
        body.pack(fill="both", expand=True, padx=8, pady=4)

        left = ttk.Frame(body)
        body.add(left, weight=1)
        ttk.Label(left, text="IMDB atsauksmes (autora vērtējums / modelis)").pack(anchor="w")
        self.tree = ttk.Treeview(left, columns=("r", "m", "t"), show="headings", height=20)
        for c, w, h in (("r", 60, "Autors"), ("m", 80, "Modelis"), ("t", 260, "Virsraksts")):
            self.tree.heading(c, text=h)
            self.tree.column(c, width=w, anchor="w" if c == "t" else "center")
        self.tree.pack(fill="both", expand=True)
        self.tree.bind("<<TreeviewSelect>>", self.on_select)
        self.summary = ttk.Label(left, text="", wraplength=400, justify="left")
        self.summary.pack(anchor="w", pady=4)

        right = ttk.Frame(body)
        body.add(right, weight=2)
        ttk.Label(right, text="Atsauksme (angliski):").pack(anchor="w")
        self.text = tk.Text(right, wrap="word", font=("Segoe UI", 11), height=18, undo=True)
        self.text.pack(fill="both", expand=True)
        self.text.insert("1.0", "The film is not bad at all, the acting is superb and I loved the ending.")
        bar = ttk.Frame(right)
        bar.pack(fill="x", pady=6)
        ttk.Button(bar, text="Novērtēt", command=self.on_predict).pack(side="left")
        ttk.Button(bar, text="Notīrīt", command=lambda: self.text.delete("1.0", "end")).pack(side="left", padx=6)
        self.result = tk.Label(bar, text="", font=("Segoe UI", 14, "bold"))
        self.result.pack(side="left", padx=12)
        self.prob = tk.Canvas(right, height=26, bg="white", highlightthickness=1,
                              highlightbackground="#ccc")
        self.prob.pack(fill="x")
        self.words = ttk.Label(right, text="", justify="left", font=("Consolas", 10))
        self.words.pack(anchor="w", pady=6)
        self.status = ttk.Label(self, text="Ielādē modeli...", relief="sunken", anchor="w", padding=3)
        self.status.pack(fill="x", side="bottom")

        for lvl in range(1, 6):
            a = 0.15 + 0.17 * lvl
            self.text.tag_configure(f"p{lvl}", background=self._mix((46, 125, 50), a))
            self.text.tag_configure(f"n{lvl}", background=self._mix((198, 40, 40), a))

    @staticmethod
    def _mix(rgb, a):
        r, g, b = (int(255 * (1 - a) + c * a) for c in rgb)
        return f"#{r:02x}{g:02x}{b:02x}"

    def set_status(self, s):
        self.ui(lambda: self.status.config(text=s))

    # --- modelis
    def _load_model(self):
        try:
            model = load_or_train(self.set_status)

            def ready():
                self.model = model
                self.status.config(text=f"Modelis gatavs: {model['name']}")
                self.on_predict()
            self.ui(ready)
        except Exception as e:  # noqa: BLE001
            self.set_status(f"Kļūda, ielādējot modeli: {e}")

    def predict(self, text):
        vec, clf = self.model["vec"], self.model["clf"]
        c = A.clean(text)
        return clf.predict_proba(vec.transform([c]))[0, 1]

    def on_predict(self):
        if not self.model:
            return
        raw = self.text.get("1.0", "end").strip()
        for t in self.text.tag_names():
            if t[0] in "pn" and t[1:].isdigit():
                self.text.tag_remove(t, "1.0", "end")
        if not raw:
            return
        p = self.predict(raw)
        pos = p >= 0.5
        self.result.config(text=f"{'POZITĪVA' if pos else 'NEGATĪVA'}  {max(p, 1 - p) * 100:.1f} %",
                           fg=A.GREEN if pos else A.RED)
        self._draw_prob(p)
        self._highlight(raw)

    def _draw_prob(self, p):
        c = self.prob
        c.delete("all")
        w = c.winfo_width() or 600
        c.create_rectangle(0, 0, w * (1 - p), 26, fill="#ef9a9a", width=0)
        c.create_rectangle(w * (1 - p), 0, w, 26, fill="#a5d6a7", width=0)
        c.create_line(w / 2, 0, w / 2, 26, dash=(3, 2))
        c.create_text(6, 13, text=f"negatīva {(1 - p) * 100:.1f} %", anchor="w")
        c.create_text(w - 6, 13, text=f"pozitīva {p * 100:.1f} %", anchor="e")

    def _highlight(self, raw):
        """Iekrāso vārdus tekstā. Tokenus meklē oriģinālajā tekstā (mazajiem
        burtiem), lai pozīcijas sakristu ar redzamo tekstu."""
        vec, clf = self.model["vec"], self.model["clf"]
        coef = np.asarray(clf.coef_).ravel()
        low = raw.lower().replace("`", "'")
        toks, w = A.token_contributions(low, vec, coef)
        if not len(w):
            return
        scale = max(1e-9, np.percentile(np.abs(w), 97))
        for (wd, a, b), val in zip(toks, w):
            lvl = int(min(1.0, abs(val) / scale) * 5)
            if lvl >= 1:
                self.text.tag_add(f"{'p' if val > 0 else 'n'}{lvl}", f"1.0+{a}c", f"1.0+{b}c")
        agg = {}
        for (wd, _, _), val in zip(toks, w):
            agg[wd] = agg.get(wd, 0) + val
        items = sorted(agg.items(), key=lambda kv: kv[1])
        neg = [f"{k} {v:+.2f}" for k, v in items[:6] if v < 0]
        pos = [f"{k} {v:+.2f}" for k, v in items[::-1][:6] if v > 0]
        self.words.config(text="Pozitīvie: " + ", ".join(pos) + "\nNegatīvie: " + ", ".join(neg))

    # --- IMDB
    def _current_id(self):
        tid = imdb_id(self.url.get())
        if tid:
            return tid, tid
        i = self.film.current()
        if i < 0:
            return None, None
        return FILMS[i][1], FILMS[i][0]

    def on_open(self):
        tid, _ = self._current_id()
        if tid:
            webbrowser.open(f"https://www.imdb.com/title/{tid}/reviews/")

    def on_load(self):
        if not self.model:
            messagebox.showinfo("Pagaidi", "Modelis vēl ielādējas.")
            return
        tid, name = self._current_id()
        if not tid:
            return
        self.set_status(f"Ielādē {name} atsauksmes no IMDB...")

        def work():
            try:
                revs = load_imdb_reviews(tid)
                self.ui(lambda: self._show_reviews(revs, name))
            except Exception as e:  # noqa: BLE001
                msg = str(e)
                self.ui(lambda: self._load_failed(msg))

        threading.Thread(target=work, daemon=True).start()

    def _load_failed(self, msg):
        self.set_status("IMDB ielāde neizdevās")
        if messagebox.askyesno(
                "IMDB nav pieejams",
                "Atsauksmes no IMDB neizdevās ielādēt:\n\n" + msg[:600] +
                "\n\nAtvērt atsauksmju lapu pārlūkā? Atsauksmi vari nokopēt un ielīmēt teksta laukā."):
            self.on_open()

    def _show_reviews(self, revs, name):
        self.reviews = revs
        self.tree.delete(*self.tree.get_children())
        agree = rated = 0
        for i, r in enumerate(revs):
            p = self.predict(r["text"])
            r["p"] = p
            m = f"{'+' if p >= .5 else '−'} {max(p, 1 - p) * 100:.0f}%"
            rt = r["rating"]
            self.tree.insert("", "end", iid=str(i), values=(f"{rt}/10" if rt else "–", m, r["title"][:80]))
            if rt and (rt >= 7 or rt <= 4):
                rated += 1
                agree += (rt >= 7) == (p >= .5)
        s = f"{name}: {len(revs)} atsauksmes."
        if rated:
            s += f" Modelis sakrīt ar autora vērtējumu {agree} no {rated} ({agree / rated * 100:.0f} %; 5–6/10 neskaita)."
        self.summary.config(text=s)
        self.set_status(s)

    def on_select(self, _):
        sel = self.tree.selection()
        if not sel:
            return
        r = self.reviews[int(sel[0])]
        self.text.delete("1.0", "end")
        self.text.insert("1.0", (r["title"] + "\n\n" if r["title"] else "") + r["text"])
        self.on_predict()

    def on_random(self):
        if not self.model:
            return
        text, y = random.choice(self.model["samples"])
        self.text.delete("1.0", "end")
        self.text.insert("1.0", A.TAG_RE.sub("\n", html.unescape(text)))
        self.on_predict()
        self.summary.config(text=f"Testa kopas atsauksme. Patiesā klase: {'pozitīva' if y else 'negatīva'}.")


if __name__ == "__main__":
    App().mainloop()
