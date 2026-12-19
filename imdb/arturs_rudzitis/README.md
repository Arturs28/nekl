# IMDB sentimenta klasifikators

Šī programma pēc angļu valodā rakstītas filmas atsauksmes prognozē noskaņojumu:
`1` — pozitīva, `0` — negatīva.

## Uzstādīšana un palaišana

No repozitorija saknes PowerShell logā:

```powershell
python -m pip install datasets scikit-learn matplotlib pandas pyarrow joblib wordcloud
python .\imdb\arturs_rudzitis\sentiment.py
```

Pirmajā palaišanas reizē `imdb\load_data.py` lejupielādē IMDB kopu un saglabā to
`imdb\data\imdb.parquet`. Programma izmanto oficiālās 25 000 treniņa un 25 000 testa
atsauksmes. Dati un uztrenētais modelis netiek pievienoti Git.

Interaktīvai atsauksmju pārbaudei:

```powershell
python .\imdb\arturs_rudzitis\sentiment.py --interactive
```

Pirmā interaktīvā palaišana apmāca un saglabā modeli; nākamajās reizēs ielādē to no
`sentiment_model.joblib`. Ievadi atsauksmi angļu valodā un saņem klasi un modeļa
pārliecību. Tukša rinda beidz programmu.

Lai atvērtu HTML lapu ar atsauksmes ievades logu un teksta rentgenu:

```powershell
python .\imdb\arturs_rudzitis\sentiment.py --web
```

Pārlūkā ievadi angļu valodas atsauksmi. Lapa tajā pašā HTML atskaitē parādīs
pozitīvā/negatīvā sentimenta prognozi, abu klašu varbūtības, svarīgākos teksta
signālus un atsauksmes rentgenu. Atskaitē ir arī piemēra rentgens. Rentgena zaļie
vārdi veicina pozitīvu, sarkanie — negatīvu prognozi; tas parāda unigrammu svarus,
kamēr pats modelis ņem vērā arī vārdu pārus. Programma novērtē pozitīvu vai negatīvu
sentimentu, nevis atsevišķas emocijas, piemēram, prieku vai dusmas.

## Darba gaita

1. `clean_text` atkodē HTML entītijas, izņem HTML tagus, normalizē atstarpes un
   pārveido tekstu mazajos burtos. Tiek izdrukāti četri nejauši treniņa piemēri.
2. `TfidfVectorizer` pārvērš vārdus un vārdu pārus skaitliskos TF-IDF vektoros.
   Tiek apmācīta loģistiskā regresija; Naive Bayes ir algoritmu salīdzinājumam.
3. Testa kopā salīdzina unigrammas, bigrammas, vārdnīcas izmēru, stop-vārdus
   (saglabājot noliegumus) un gala modeli ar `sublinear_tf`. Katram variantam
   aprēķina accuracy un F1-score. Parametri netiek izvēlēti pēc testa rezultātiem.
4. Gala modeļa kļūdu analīzē izvada trīs vispārliecinātākās kļūdainās prognozes,
   to svarīgākos pozitīvos/negatīvos signālus un iespējamos kļūdu veidus.

## Rezultāti

Pilnā palaišana saglabā:

| Fails | Saturs |
|---|---|
| `report/1_top_words.png` | 15 spēcīgākie pozitīvie un negatīvie vārdi/frāzes |
| `report/2_confusion_matrix.png` | testa kopas 2×2 kļūdu matrica |
| `report/3_experiments.png` | accuracy un F1-score salīdzinājums |
| `report/4_confidence_histogram.png` | pareizo un kļūdaino prognožu pārliecības histogramma (0–1) |
| `report/5_roc_pr.png` | ROC un Precision-Recall līknes |
| `report/6_length_effect.png` | accuracy un pozitīvo atsauksmju īpatsvars pēc teksta garuma |
| `report/7_wordcloud_positive.png` | vārdu mākonis no pozitīvajām treniņa atsauksmēm |
| `report/8_wordcloud_negative.png` | vārdu mākonis no negatīvajām treniņa atsauksmēm |
| `report/results.md` | skaitliskie eksperimentu rezultāti |
| `report/errors.md` | trīs kļūdainās prognozes ar augstāko pārliecību |
| `report/report.html` | pilna HTML atskaite ar tabulu, iegultām diagrammām un kļūdu analīzi |

Rezultāti var nedaudz atšķirties atkarībā no bibliotēku versijām. Mērķis ir sasniegt
vismaz aptuveni 88–90% accuracy; to apstiprina tikai pēc pilnas programmas palaišanas.
