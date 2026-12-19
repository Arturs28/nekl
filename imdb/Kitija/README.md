# IMDB sentimenta klasifikators

Programma nosaka, vai angļu valodas filmas atsauksme ir pozitīva (`1`) vai negatīva (`0`).

## Palaišana

No šīs mapes:

```bash
python sentiment.py
python sentiment.py --interactive
```

### Atsauksmju analīzes programma

Ja vienkārši vēlies ierakstīt vai iedot atsauksmes, izmantot atsevišķo [analyze_reviews.py](analyze_reviews.py):

```bash
python analyze_reviews.py
python analyze_reviews.py --text "This movie was brilliant!"
python analyze_reviews.py --file reviews.txt
```

Bez parametriem programma atver interaktīvu ievadi. Ar `--text` analizē vienu atsauksmi no
komandrindas. Ar `--file` analizē teksta failu, kur katrā aizpildītajā rindā ir viena atsauksme.
Pirms palaišanas jābūt saglabātam `model.joblib` — to izveido `python sentiment.py`.
Analīzes rezultāti tiek papildus vizualizēti:

- `report/analyzed_reviews_probabilities.png` — negatīvās un pozitīvās klases iespējamības;
- `report/analyzed_reviews.html` — grafiska atskaite ar iespējām katrai atsauksmei un teksta
  rentgena izkrāsojumu pēc modeļa vārdu svariem.

Pirmā palaišana izmanto `imdb/load_data.py`, lejupielādē datus no Hugging Face, ja lokālais
`imdb/data/imdb.parquet` vēl nav izveidots. Pilnajā palaišanā tiek trenēti vairāki modeļi un
saglabāta atskaite mapē `report/`.
Nepieciešamā papildus bibliotēka: `pip install wordcloud`.

## Darba gaita

1. Atsauksmes attīra no HTML tagiem un liekajām atstarpēm, pēc tam pārvērš mazajos burtos.
2. Teksts tiek pārveidots par TF-IDF vektoriem; loģistiskā regresija un Naive Bayes tiek
   salīdzināti uz 25 000 testa atsauksmēm.
3. Eksperimentos tiek salīdzināti 1-grammas, 1–2 grammas, vārdnīcas izmērs, `min_df`,
   stop-vārdu ietekme un klasifikatori.
4. Gala modelis tiek saglabāts `model.joblib`, lai to var izmantot interaktīvajā pārbaudē.

## Atstāta atskaite

`report/experiments.png` — eksperimentu Accuracy/F1 salīdzinājums.

`report/top_words.png` — 15 negatīvie un 15 pozitīvie svarīgākie vārdi/frāzes.

`report/confusion_matrix.png` — 2×2 kļūdu matrica.

`report/results.md` — eksperimentu tabula.

`report/errors.md` — vispārliecinātākās kļūdainās prognozes.

`report/report.html` — vienota HTML atskaite ar eksperimentu tabulu, diagrammām un kļūdu analīzi.

Papildus atskaites faili:

- `report/confidence_histogram.png` — pareizo un kļūdaino prognožu pārliecības sadalījums.
- `report/roc_pr.png` — ROC un Precision-Recall līknes.
- `report/positive_wordcloud.png` un `report/negative_wordcloud.png` — pozitīvo un negatīvo atsauksmju vārdu mākoņi.
- `report/length_effect.png` — precizitātes un klašu sadalījuma analīze pēc atsauksmes garuma.
- `report/text_xray.html` — 4 nejauši izvēlētas testa atsauksmes ar vārdus iekrāsotus pēc modeļa svara.
