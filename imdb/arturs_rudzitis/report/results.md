# Eksperimentu rezultāti

| Modelis | Accuracy | F1-score | Pazīmes | Laiks |
|---|---:|---:|---:|---:|
| Baseline: unigrammas, 5k | 0.8828 | 0.8830 | 5,000 | 4.5s |
| Bigrammas, 5k | 0.8888 | 0.8895 | 5,000 | 14.2s |
| Bigrammas, 20k | 0.8950 | 0.8954 | 20,000 | 14.5s |
| Angļu stop-vārdi (noliegumi saglabāti) | 0.8870 | 0.8872 | 20,000 | 11.7s |
| Multinomial Naive Bayes, 20k | 0.8663 | 0.8654 | 20,000 | 14.5s |
| Gala modelis: bigrammas, sublinear TF | 0.9034 | 0.9034 | 50,000 | 15.2s |
