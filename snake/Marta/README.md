# Marta · Čūska, kas mācās

[Atvērt vizuālo atskaiti](report/report.html) · [Aizstāvēšanas jautājumi un atbildes](AIZSTAVESANA.md)

60 turnīra spēlēs čūska apēda 1215 ābolus. Vidējais pieauga no 15,50 līdz 20,25. Ķermeņa tuvumā pavadīto soļu īpatsvars saruka no 18,88 % līdz 1,96 %, sadursmju skaits ar ķermeni no 36 līdz 31. Sadursmes ar ārējo malu pieauga no 0 līdz 3.

## Palaišana

Komandas izpilda šajā mapē ar Python 3.13. Animācijai vajag Tkinter.
Pārējās programmas lieto Python standarta bibliotēku.

- `python live.py` atver animāciju ar 30 000 treniņa spēlēm atmiņā. Kartes maiņa sāk treniņu no jauna.
- `python train.py` trenē labāko variantu 100 000 pamata un 3000 papildu spēlēs un pārraksta `q_table.json`.
- `agent.py` turnīram ielādē tabulu blakus failam. Funkcija `act(view)` atgriež 0, 1 vai 2.

## Eksperimenti

Katrai versijai izmantoju 20 spēles katrā kartē ar seed 42–61. Turnīra vidējais aptver tikai pirmās trīs kartes. Papildu kartēs un Martas kartē aģenta nejaušo izvēļu ģeneratoru katrai kartei palaidu no jauna ar seed 42. Neviena no šīm trim kartēm nebija treniņā.

| Variants | Treniņi | Karte 1 | Karte 2 | Karte 3 | Vidēji | Mana karte |
| --- | --- | --- | --- | --- | --- | --- |
| Nejaušais | — | 0,00 | 0,10 | 0,00 | 0,03 | 0,10 |
| Bāzes aģents | 11 000 | 23,90 | 3,80 | 7,15 | 11,62 | 6,65 |
| Trīs kartes | 30 000 | 21,25 | 11,05 | 8,75 | 13,68 | 4,45 |
| Mainīgs ε | 30 000 | 22,25 | 6,50 | 6,00 | 11,58 | 4,25 |
| 14 pazīmes · 30 000 | 30 000 | 20,25 | 5,50 | 2,60 | 9,45 | 5,70 |
| 14 pazīmes · 100 000 | 100 000 | 23,25 | 15,90 | 6,55 | 15,23 | 7,40 |
| Attālums un atlīdzība | 100 000 | 23,80 | 12,95 | 5,70 | 14,15 | 8,00 |
| Malu sadursmes | 100 000 | 25,10 | 13,30 | 8,10 | 15,50 | 7,80 |
| Ķermeņa tuvums | 103 000 | 27,95 | 18,90 | 13,90 | 20,25 | 20,00 |

Bāzes aģents trenējās pirmajā kartē ar 11 pazīmēm. Pārējie treniņi mainīja pirmās trīs kartes pēc kārtas. Papildu trīs pazīmes rāda šķēršļus divas šūnas taisni, pa labi un pa kreisi. Treniņa spēļu seed sākas ar 62, darbību ģeneratora seed ir 42. Lietoju α = 0,1, γ = 0,9 un ε = 0,1. Mainīgā ε eksperimentā izpētes varbūtība lineāri kritās no 1 līdz 0,01.

Atskaites 1.–7. attēlā redzami treniņi, 8. attēlā čūskas izskats dažādos posmos un 9. attēlā visu karšu rezultāti.

## Kartes malas

Katrā no trim kustības virzieniem čūska mēra attālumu līdz ārējai rindai vai kolonnai. Attālumus no trim šūnām apvienoju vienā grupā. Pirmajā variantā katrai grupai krāju visu saņemto atlīdzību vidējo. Otrajā krāju tikai zaudējumus no faktiskām sadursmēm ar malu, citos soļos ieskaitot nulli. Ar šiem vidējiem inicializēju jaunas Q tabulas rindas. Turpmāk vērtības maina parastā Q-learning formula. Visas trīs darbības vienmēr ir pieejamas.

Tabulā saskaitītas sadursmes ar ārējo malu kopš treniņa sākuma.

| Variants | 100 | 1000 | 10 000 | 100 000 |
| --- | --- | --- | --- | --- |
| 14 pazīmes · 100 000 | 61 | 355 | 3830 | 38018 |
| Attālums un atlīdzība | 54 | 475 | 3831 | 38474 |
| Malu sadursmes | 49 | 285 | 3514 | 37544 |

Pirmajās 1000 spēlēs sadursmju skaits ar malu samazinājās no 355 līdz 285 (par 19,7 %). Visās 100 000 spēlēs starpība saruka līdz 1,2 %. Šis ir viena atkārtojama treniņa rezultāts.

## Ķermeņa tuvums

Pēc 100 000 spēlēm vēl 3000 spēlēs (seed 110000–112999, ε = 0,02) apguvu ķermeņa tuvuma ietekmi. Atsevišķā tabulā uzskaitīju −1,5 par gājienu, pēc kura galvai blakus bija ķermenis, izņemot kaklu un astes galu. Sadursmes sodu attiecināju arī uz pieciem iepriekšējiem soļiem ar koeficientu 0,85. Katrai darbībai Q vērtībai pieskaitu seškāršu vidējo apgūto korekciju. Parametrus salīdzināju atsevišķās spēlēs ar seed 200000–200059 katrā kartē. Skatīt 12. attēlu. Animācijā redzams pirmais treniņa posms.

## Secinājumi

- Bāzes aģents redz ābola pusi un tūlītējās briesmas. Vienāds pazīmju kopums var aprakstīt gan brīvu ceļu, gan situāciju, kurā jāapiet siena. Trešajā kartē labākais aģents 11 no 20 spēlēm beidza, pārāk ilgi neatrodot ābolu.
- Ar 14 pazīmēm ilgāks treniņš palielināja turnīra vidējo no 9,45 līdz 15,23. Mainīgais ε 11 pazīmju modelī deva zemāku rezultātu nekā fiksētais ε.
- Turnīrā aģents 31 reizi ietriecās ķermenī, 23 reizes riņķoja, 3 reizes ietriecās iekšsienā un 3 reizes ārējā malā. Skatīt 10. un 11. attēlu.
- Savā 16 × 16 kartē ar 178 brīvām šūnām aģents apēda vidēji 20,00 ābolus.

## Atskaites atkārtošana

1. `python experiments.py` atkārto treniņus, salīdzina iepriekšējās tabulas un saglabā abu malu eksperimentu tabulas un treniņu datus.
2. `python body_training.py` izveido papildu tabulu no malu eksperimenta un saglabā treniņa rezultātus.
3. `python evaluate.py` izspēlē pārbaudes spēles un pārbauda rezultātus ar kopīgo turnīra funkciju.
4. `python make_report.py` no saglabātajiem datiem izveido SVG attēlus, HTML atskaiti un šo README.

Atskaiti var atvērt lokāli bez interneta. Pārvietojot to, saglabā visu `report/` mapi kopā.
