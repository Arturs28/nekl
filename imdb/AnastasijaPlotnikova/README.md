# IMDB sentimenta klasifikators

Programma klasificē angļu valodas filmu atsauksmes: `1` — pozitīva, `0` — negatīva.
Darba prasības ir aprakstītas [IMDB noteikumos](../RULES.md).

## Palaišana

No repozitorija saknes:

```bash
python imdb/AnastasijaPlotnikova/sentiment.py
python imdb/AnastasijaPlotnikova/sentiment.py --interactive
python imdb/AnastasijaPlotnikova/sentiment.py --show
```

Pirmajā pilnajā palaišanas reizē `imdb/load_data.py` ielādē datus, ja tie nav lokāli,
un saglabā tos `imdb/data/imdb.parquet`. Pilnā programma salīdzina teksta vektorizācijas
un klasifikatoru variantus, izvēlas loģistiskās regresijas `C` parametru validācijas
kopā, pēc tam saglabā gala modeli un atskaiti.

## Darba gaita

1. `clean_text()` atkodē HTML entītijas, noņem HTML tagus, normalizē atstarpes un
   pārveido tekstu mazajos burtos. Konsolē tiek parādīti četri nejauši treniņa piemēri.
2. Bāzes variants ir TF-IDF ar unigrammām un 5 000 pazīmēm, kopā ar loģistisko regresiju.
3. Salīdzinājumā pārbaudītas bigrammas, vārdnīcas izmērs, `min_df`, angļu stop-vārdi
   (arī variants, kurā saglabāti noliegumi), Naive Bayes un LinearSVC. Gala modeļa
   regularizācija izvēlēta, izmantojot tikai treniņa datu validācijas daļu.
4. Interaktīvais režīms pieņem atsauksmi, prognozē klasi un parāda modeļa pārliecību.
   Trīs pārliecinātākās kļūdas un to ietekmējošās pazīmes tiek saglabātas atskaitē.

## Ģenerētie rezultāti

Mapē `report/` tiek saglabāti:

* `results.md` — accuracy, F1-score un pazīmju skaits visiem eksperimentiem;
* `errors.md` — trīs pārliecinātākās kļūdas, ticamības rādītājs un pazīmes;
* `1_top_words.png` — 15 pozitīvie un 15 negatīvie modeļa vārdi/frāzes;
* `2_confusion_matrix.png` — testa kopas kļūdu matrica;
* `3_experiments.png` — accuracy un F1-score salīdzinājums;
* `4_confidence.png` — pārliecība pareizām un kļūdainām prognozēm;
* `5_roc_pr.png` — ROC un Precision-Recall līknes;
* `6_wordclouds.png` — pozitīvo un negatīvo vārdu mākoņi;
* `7_length_effect.png` — modeļa precizitāte atkarībā no atsauksmes garuma;
* `8_text_xray.html` — 3–5 atsauksmes ar vārdu svaru iekrāsošanu.

Modelis `model.joblib` tiek izveidots pirmajā pilnajā vai interaktīvajā palaišanā.
