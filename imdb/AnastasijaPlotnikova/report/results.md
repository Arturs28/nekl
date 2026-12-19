# Eksperimentu rezultāti

| Eksperiments | Accuracy | F1-score | Pazīmju skaits | Laiks (s) |
|---|---:|---:|---:|---:|
| Bāzes modelis: 1-gramma, 5k | 0.8828 | 0.8830 | 5,000 | 5.0 |
| Bigrammas: 1-2, 20k | 0.8950 | 0.8954 | 20,000 | 14.4 |
| Lielāka vārdnīca: 50k, min_df=2 | 0.8947 | 0.8950 | 50,000 | 15.0 |
| Stop-vārdi: english | 0.8798 | 0.8801 | 308,399 | 9.1 |
| Stop-vārdi, saglabājot noliegumus | 0.8852 | 0.8854 | 314,349 | 9.1 |
| Naive Bayes: 1-2, min_df=2 | 0.8674 | 0.8634 | 436,587 | 13.3 |
| LinearSVC: 1-2, min_df=2 | 0.9021 | 0.9020 | 436,587 | 13.3 |
| Uzlabots LR: bigrammas, C=10 | 0.9060 | 0.9062 | 436,582 | 14.0 |

Precizitātes izmaiņa no bāzes modeļa līdz labākajam: +2.32 procentpunkti.

Visi eksperimenti ir novērtēti uz norādītās testa kopas. C parametrs uzlabotajam modelim izvēlēts atsevišķā validācijas kopā no treniņa datiem.
