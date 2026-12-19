"""Izveido HTML atskaiti un README no atkārtojamiem eksperimentiem."""
import json
from collections import Counter
from statistics import mean
from charts import curve, pictures, comparison, causes, heat, fmt, LABELS
from evaluate import IDS, NAMES, ROOT, OUT


def read(key):
    return json.loads((OUT / f"{key}.json").read_bytes())


data = read("evaluation")
results = {k: [mean(row[0] for row in group) for group in data[k]] for k in IDS}
overall = {k: mean(v[:3]) for k, v in results.items()}
best = max(IDS, key=overall.get)
names = dict(zip(IDS, NAMES))
runs = {k: read(k) for k in IDS[1:] if k != "30000"}
runs["30000"] = {"scores": runs["100000"]["scores"][:30000]}
rows = []
for k in IDS:
    size = len(runs[k]["scores"]) if k in runs else 0
    if k == "body":
        size += len(runs["border"]["scores"])
    rows.append([names[k], f"{size:,}".replace(",", " ") if size else "—",
                 *map(fmt, results[k][:3]), fmt(overall[k]), fmt(results[k][-1])])
columns = ["Variants", "Treniņi", "Karte 1", "Karte 2", "Karte 3", "Vidēji", "Mana karte"]
figures = []


def figure(title, file, conclusion):
    n = len(figures) + 1
    figures.append(f'<figure id="f{n}"><h3>{n}. attēls · {title}</h3>'
                   f'<a href="{file}"><img src="{file}" alt="{title}"></a>'
                   f'<figcaption>{conclusion}</figcaption></figure>')


for key in IDS[1:-1]:
    scores = runs[key]["scores"]
    filename = f"likne-{key}.svg"
    curve(filename, scores)
    a, b = mean(scores[:1000]), mean(scores[-1000:])
    figure(names[key], filename, f"Pirmajās 1000 spēlēs čūska apēda vidēji {fmt(a)} ābolus, "
           f"pēdējās 1000 spēlēs {fmt(b)}. Rekords treniņā bija {max(scores)} āboli.")

pictures(runs["border"]["pictures"])
snapshots = [len(v[0])-3 for v in runs["border"]["pictures"].values()]
figure("Trīs treniņa brīži pirmajā kartē", "posmi.svg",
       f"Šajās spēlēs čūska apēda attiecīgi {', '.join(map(str, snapshots))} ābolus. "
       "Atsevišķu spēļu iznākums svārstās, tāpēc progresu vērtēju arī pēc vidējā rezultāta.")
comparison([(s, results[k]) for s,k in zip(["Nejaušais", "Bāzes aģents", "Labākais aģents"],
                                           ["random","base",best])])
figure("Vidējais ābolu skaits 20 spēlēs katrā kartē", "salidzinajums.svg",
       f"Labākais aģents turnīrā ieguva vidēji {fmt(overall[best])} ābolus. "
       f"Martas kartē bez papildu treniņa tas ieguva {fmt(results[best][-1])} ābolus.")
games = data[best]
causes(games)
counts = Counter(c for group in games[:3] for _,c,_ in group)
figure("Kāpēc spēle beidzās", "iemesli.svg",
       f"No 60 turnīra spēlēm {counts['Ķermenis']} beidzās ar sadursmi ar ķermeni, "
       f"{counts['Riņķošana']} ar riņķošanu, {counts['Iekšsiena']} pie iekšsienas un "
       f"{counts['Mala']} pie ārējās malas.")
heat(games)
peaks = [max(Counter(tuple(p) for _,_,p in g).values()) for g in games]
figure("Nāves vietas visās sešās kartēs", "vietas.svg",
       f"Visbiežāk vienā šūnā čūska gāja bojā {max(peaks)} reizes "
       f"({LABELS[peaks.index(max(peaks))]}). Sadursmēm atzīmēta šūna, kurā čūska mēģināja "
       "ieiet, bet riņķošanai atzīmēta pēdējā galvas pozīcija.")


def html_table(head, body):
    header = "".join(f"<th>{x}</th>" for x in head)
    cells = "".join("<tr>" + "".join(f"<td>{x}</td>" for x in r) + "</tr>" for r in body)
    return f'<div class="scroll"><table><thead><tr>{header}</tr></thead><tbody>{cells}</tbody></table></div>'


edge_rows = [[names[k], *(sum(runs[k]["deaths"][:n]) for n in (100,1000,10000,100000))]
             for k in ("100000", "edges", "border")]
edge_head = ["Variants", "100", "1000", "10 000", "100 000"]
curve("likne-body.svg", runs["body"]["scores"])
figure("Ķermeņa tuvums · 3000 papildu spēles", "likne-body.svg",
       "Šajā posmā iepriekšējais aģents vāca piemērus, vidēji apēdot "
       f"{fmt(mean(runs['body']['scores']))} ābolus spēlē. Jaunās vērtības izmantoju pēc posma beigām.")
body_method = ("Pēc 100 000 spēlēm vēl 3000 spēlēs (seed 110000–112999, ε = 0,02) "
               "apguvu ķermeņa tuvuma ietekmi. Atsevišķā tabulā uzskaitīju −1,5 par gājienu, "
               "pēc kura galvai blakus bija ķermenis, izņemot kaklu un astes galu. "
               "Sadursmes sodu attiecināju arī uz pieciem iepriekšējiem soļiem ar koeficientu 0,85. "
               "Katrai darbībai Q vērtībai pieskaitu seškāršu vidējo apgūto korekciju. "
               "Parametrus salīdzināju atsevišķās spēlēs ar seed 200000–200059 katrā kartē.")

method = ("Katrai versijai izmantoju 20 spēles katrā kartē ar seed 42–61. "
          "Turnīra vidējais aptver tikai pirmās trīs kartes. Papildu kartēs un Martas kartē "
          "aģenta nejaušo izvēļu ģeneratoru katrai kartei palaidu no jauna ar seed 42. "
          "Neviena no šīm trim kartēm nebija treniņā.")
learning = ("Bāzes aģents trenējās pirmajā kartē ar 11 pazīmēm. Pārējie treniņi mainīja "
            "pirmās trīs kartes pēc kārtas. Papildu trīs pazīmes rāda šķēršļus divas šūnas "
            "taisni, pa labi un pa kreisi. Treniņa spēļu seed sākas ar 62, darbību ģeneratora "
            "seed ir 42. Lietoju α = 0,1, γ = 0,9 un ε = 0,1. Mainīgā ε eksperimentā "
            "izpētes varbūtība lineāri kritās no 1 līdz 0,01.")
edge_method = ("Katrā no trim kustības virzieniem čūska mēra attālumu līdz ārējai rindai vai "
               "kolonnai. Attālumus no trim šūnām apvienoju vienā grupā. Pirmajā variantā "
               "katrai grupai krāju visu saņemto atlīdzību vidējo. Otrajā krāju tikai zaudējumus "
               "no faktiskām sadursmēm ar malu, citos soļos ieskaitot nulli. Ar šiem vidējiem "
               "inicializēju jaunas Q tabulas rindas. Turpmāk vērtības maina parastā Q-learning "
               "formula. Visas trīs darbības vienmēr ir pieejamas.")
finding = ("Pirmajās 1000 spēlēs sadursmju skaits ar malu samazinājās no 355 līdz 285 "
           "(par 19,7 %). Visās 100 000 spēlēs starpība saruka līdz 1,2 %. "
           "Šis ir viena atkārtojama treniņa rezultāts.")
summary = ("60 turnīra spēlēs čūska apēda 1215 ābolus. Vidējais pieauga no 15,50 līdz 20,25. "
           "Ķermeņa tuvumā pavadīto soļu īpatsvars saruka no 18,88 % līdz 1,96 %, "
           "sadursmju skaits ar ķermeni no 36 līdz 31. Sadursmes ar ārējo malu pieauga no 0 līdz 3.")
why = ("Bāzes aģents redz ābola pusi un tūlītējās briesmas. Vienāds pazīmju kopums var "
       "aprakstīt gan brīvu ceļu, gan situāciju, kurā jāapiet siena. Trešajā kartē "
       "labākais aģents 11 no 20 spēlēm beidza, pārāk ilgi neatrodot ābolu.")
assert best == "body" and overall[best] == 20.25
assert edge_rows[-1][2] == 285 and edge_rows[0][2] == 355
css = """*{box-sizing:border-box}body{margin:0;background:#f2f5f2;color:#18353b;font:17px/1.55 "Segoe UI",sans-serif}
header{background:#102e33;color:white;padding:42px 0 34px}
main,.wrap{max-width:1080px;padding:0 24px;margin:auto}h1{font-size:clamp(34px,6vw,66px);letter-spacing:-.04em;margin:8px 0;line-height:1.13}
header p{max-width:760px;color:#c5e1dc}small{color:#74dfb4;font-weight:700;letter-spacing:2px}
nav{display:flex;flex-wrap:wrap;gap:14px 28px;margin-top:22px}nav a{color:#99ebce;text-underline-offset:5px}
h2{font-size:29px;letter-spacing:-.03em;line-height:1.2;margin:44px 0 15px}
h3{margin:0 0 12px;font-size:20px}p{max-width:890px}
.scroll{overflow:auto}table{border-collapse:collapse;width:100%;background:white;font-variant-numeric:tabular-nums;white-space:nowrap}
th,td{text-align:right;padding:10px 14px;border-bottom:1px solid #dfe9e5}th{background:#20464c;color:white;font-size:15px}
td:first-child,th:first-child{text-align:left}tbody tr:hover{background:#dbf4ea}
figure{background:white;border:1px solid #dce5e1;border-radius:14px;margin:20px 0;padding:24px;break-inside:avoid}
img{display:block;width:100%}figcaption{margin-top:16px;border-left:4px solid #00826c;padding-left:14px}
footer{padding:30px 0;color:#52686a}a{color:#006955}
@media(max-width:650px){figure{padding:12px;overflow:auto}img{min-width:640px}main,.wrap{padding:0 14px}}
@media print{header{background:white;color:#18353b}header p,small{color:inherit}nav{display:none}figure{padding:10px}body{font-size:13px}}"""
page = f"""<!doctype html>
<html lang="lv"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Marta · Čūska, kas mācās</title><style>{css}</style></head>
<body><header><div class="wrap"><small>MARTA / Q-LEARNING</small>
<h1>Čūska, kas mācās</h1><p>{summary}</p>
<nav><a href="#rez">Rezultāti</a><a href="#malas">Kartes malas</a>
<a href="#liknes">Treniņi</a><a href="#f8">Spēles laukums</a><a href="#f9">Kartes</a>
<a href="#f10">Nāves iemesli</a></nav></div></header>
<main><h2 id="rez">Kurš variants savāca visvairāk ābolu?</h2>
<p>{method}</p>{html_table(columns, rows)}
<p>9. attēlā salīdzinu trīs aģentus visās sešās kartēs. Martas kartē izvēlētais aģents
savāca 400 ābolus 20 spēlēs jeb 20,00 vidēji. Šo karti neizmantoju aģenta izvēlei.</p>
<h2 id="malas">Cik ātri čūska apgūst kartes malas?</h2>
<p>{edge_method}</p><p>Tabulā redzamas sadursmes ar ārējo malu no treniņa sākuma līdz norādītajai spēlei.
Iekšējās sienas skaitu atsevišķi.</p>{html_table(edge_head,edge_rows)}
<p>{finding} Trīs variantu mācīšanās līknes redzamas 5., 6. un 7. attēlā.</p>
<h2 id="liknes">Kā mainījās rezultāts treniņā?</h2><p>{learning}</p>
<p>1.–7. attēlā katrs pelēkais punkts atbilst vienai spēlei. Zaļā līnija rāda pēdējo
100 spēļu vidējo, sākumā izmantojot visas pieejamās spēles. 4. attēlā redzamas 5. attēla
pirmās 30 000 spēles. Šajā posmā iegūtā Q tabula precīzi sakrita ar īsākā treniņa tabulu.</p>
{''.join(figures[:7])}
<h2>Čūska treniņā un pārbaudē</h2>
<p>8. attēlā redzamas izvēlētā treniņa 10., 100. un 1000. spēles beigas. Tumšzaļa ir galva,
gaišzaļš ir ķermenis, sarkans ir ābols. 9. attēlā aģenti spēlē bez papildu mācīšanās.</p>
{''.join(figures[7:9])}
<h2>Kur un kāpēc čūska iet bojā?</h2>
<p>{why} 10. attēlā saskaitīti spēļu beigu iemesli, 11. attēlā atzīmētas to vietas.
Abos izmantotas tās pašas 120 labākā aģenta pārbaudes spēles.</p>
{''.join(figures[9:11])}
<h2>Kā čūska mācījās ieturēt distanci?</h2>
<p>{body_method} 12. attēlā redzams šis papildu treniņa posms.</p>{figures[11]}
<footer>Marta · 14 pazīmes · 2031 apgūts stāvoklis · <a href="evaluation.json">Pārbaudes dati (JSON)</a></footer>
</main></body></html>"""
(OUT / "report.html").write_text(page, encoding="utf-8")


def markdown_table(head, body):
    return "\n".join("| " + " | ".join(map(str, row)) + " |"
                     for row in [head, ["---"]*len(head), *body])


readme = f"""# Marta · Čūska, kas mācās

[Atvērt vizuālo atskaiti](report/report.html) · [Aizstāvēšanas jautājumi un atbildes](AIZSTAVESANA.md)

{summary}

## Palaišana

Komandas izpilda šajā mapē ar Python 3.13. Animācijai vajag Tkinter.
Pārējās programmas lieto Python standarta bibliotēku.

- `python live.py` atver animāciju ar 30 000 treniņa spēlēm atmiņā. Kartes maiņa sāk treniņu no jauna.
- `python train.py` trenē labāko variantu 100 000 pamata un 3000 papildu spēlēs un pārraksta `q_table.json`.
- `agent.py` turnīram ielādē tabulu blakus failam. Funkcija `act(view)` atgriež 0, 1 vai 2.

## Eksperimenti

{method}

{markdown_table(columns,rows)}

{learning}

Atskaites 1.–7. attēlā redzami treniņi, 8. attēlā čūskas izskats dažādos posmos un 9. attēlā visu karšu rezultāti.

## Kartes malas

{edge_method}

Tabulā saskaitītas sadursmes ar ārējo malu kopš treniņa sākuma.

{markdown_table(edge_head,edge_rows)}

{finding}

## Ķermeņa tuvums

{body_method} Skatīt 12. attēlu. Animācijā redzams pirmais treniņa posms.

## Secinājumi

- {why}
- Ar 14 pazīmēm ilgāks treniņš palielināja turnīra vidējo no 9,45 līdz 15,23. Mainīgais ε 11 pazīmju modelī deva zemāku rezultātu nekā fiksētais ε.
- Turnīrā aģents 31 reizi ietriecās ķermenī, 23 reizes riņķoja, 3 reizes ietriecās iekšsienā un 3 reizes ārējā malā. Skatīt 10. un 11. attēlu.
- Savā 16 × 16 kartē ar 178 brīvām šūnām aģents apēda vidēji 20,00 ābolus.

## Atskaites atkārtošana

1. `python experiments.py` atkārto treniņus, salīdzina iepriekšējās tabulas un saglabā abu malu eksperimentu tabulas un treniņu datus.
2. `python body_training.py` izveido papildu tabulu no malu eksperimenta un saglabā treniņa rezultātus.
3. `python evaluate.py` izspēlē pārbaudes spēles un pārbauda rezultātus ar kopīgo turnīra funkciju.
4. `python make_report.py` no saglabātajiem datiem izveido SVG attēlus, HTML atskaiti un šo README.

Atskaiti var atvērt lokāli bez interneta. Pārvietojot to, saglabā visu `report/` mapi kopā.
"""
(ROOT / "README.md").write_text(readme, encoding="utf-8")
