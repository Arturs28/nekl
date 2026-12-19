# IMDB sentimenta analīze: Eduards

Atskaite: [report/report.html](report/report.html) (attēli ir PNG faili mapē `report/`).

| Fails | Ko dara |
|---|---|
| `analize.py` | Visi eksperimenti, gala modelis un atskaite `report/report.html` (~8 min) |
| `analize.py --predict` | Savas atsauksmes pārbaude konsolē |
| `app.py` | Grafiska lietotne: atsauksmes vērtējums, vārdu iekrāsošana, IMDB filmu atsauksmes |

Bibliotēkas: `pip install scikit-learn pandas pyarrow matplotlib wordcloud datasets`.
Dati tiek ielādēti ar kopīgo `imdb/load_data.py` un glabājas `imdb/data/` (Git to ignorē).
Lietotnes modelis saglabājas `imdb/data/eduards_model.pkl`.

## Rezultāts

Gala modelis: NB-LogReg (binārās 1–3 vārdu frāzes, svari pēc Naive Bayes, loģistiskā regresija C = 4).
Testa kopā accuracy **91,70 %**, F1 91,74 %; bāzes modelis (TF-IDF + LogReg) 88,28 %.

Atskaitē ir vairāk, nekā prasa RULES.md: 7 eksperimentu grupas validācijas kopā, regularizācijas un
mācīšanās līknes, bootstrap intervāls un McNemar tests, kalibrācija, sliekšņa ietekme, noliegumu un
garuma analīze, autoru vērtējumu (7/10) ietekme, 6 vārdu mākoņi, teksta „rentgens” un paša atsauksmes.

## Lietotne

`python app.py`: ieraksti atsauksmi un nospied „Novērtēt”. Augšā var izvēlēties filmu vai ielīmēt IMDB
saiti un ielādēt atsauksmes; modeļa prognozi var salīdzināt ar autora vērtējumu. IMDB bieži bloķē
automātisku ielādi; tad lietotne piedāvā atvērt atsauksmju lapu pārlūkā, lai atsauksmi nokopētu un ielīmētu.
