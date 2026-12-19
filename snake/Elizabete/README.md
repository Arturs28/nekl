# Čūska, kas mācās — Elizabete

Turnīra aģents izmanto Q-learning tabulu, kas apmācīta mēģinot un saņemot spēles vides atalgojumu. `agent.py` tikai nolasa iemācīto tabulu un izvēlas darbību ar augstāko Q vērtību; tajā nav BFS, A* vai gatava ceļa uz ābolu.

## Palaišana

No `snake/Elizabete/` mapes:

```powershell
python live.py
python train.py
python report.py
python ../tournament.py
```

Pilnais treniņš apmāca trīs pazīmju variantus, saglabā labāko tabulu `q_table.json` un salīdzinājuma datus `report/results.json`. Parametrus var mainīt, piemēram:

```powershell
python train.py --games 30000 --validation-interval 2000 --workers 3
```

## Modeļi un eksperimentu plāns

| Variants | Stāvokļa pazīmes | Ko pārbauda |
|---|---|---|
| E0 | Ābola relatīvais virziens un trīs tuvākās briesmas | Q-learning bāze |
| E1 | E0 + sienas/ķermeņa redzamības attālums taisni, pa labi un pa kreisi | Vai agrāks šķēršļu signāls novērš ieiešanu slēgtā telpā |
| E2 | E1 + čūskas garuma josla | Vai garuma konteksts palīdz izvairīties no paša ķermeņa |

Treniņš izmanto kartes 1–5. Kartes 4 un 5 ir papildu treniņkartes, bet turnīrā tiek vērtētas kartes 1–3. Elizabetes paša karte treniņā netiek izmantota, lai izmērītu zināšanu pārnesi. Treniņa sēklas sākas no 1000, validācijai izmanto 3000–3009, bet turnīra vērtējumam — 42–61.

## Karte 4: sienas kļūmes analīze

Pirms karšu 4/5 iekļaušanas treniņā Elizabetes vecā Q tabula vidēji apēda 3,75 ābolus 20 spēlēs kartē 4, bet Artūra aģents — 9,4. Seed 54 Elizabetes čūska pēc 4 āboliem 41. gājienā nonāca `(7, 8)` ar galvu uz leju; visas trīs atļautās darbības nākamajā stāvoklī bija bīstamas. Iepriekšējā gājienā tā izvēlējās īso dienvidu kabatu, jo Q stāvoklī nebija informācijas par sienām dažus soļus tālāk.

Lai to labotu, jaunajā variantā ir lokālas redzamības attāluma pazīmes uz priekšu, pa labi un pa kreisi. Tās tikai apraksta stāvokli; Q-learning joprojām izvēlas darbību. Treniņā tagad ir kartes 1–5, lai čūska pieredzētu telpu un durvju konfigurācijas, kuras izraisīja šo kļūmi.

Mācīšanās līkne un labākais checkpoints tiek izvēlēti pēc validācijas sēklām 3000–3009, nevis turnīra sēklām. Validācijas mērķis piešķir vienādu svaru oficiālo karšu vidējam un kartei 4, savukārt oficiālo turnīra rezultātu uzrāda atsevišķi. Pēc treniņa `report.py` izveido `report/report.html` ar mācīšanās līkni, pirms/pēc spēļu stāvokļiem, nejaušā/bāzes/Artūra/labākā aģenta salīdzinājumu, nāves iemesliem un siltumkarti.

## Rezultāti

30 000 apmācības spēļu variantu salīdzinājums (vidējie āboli; 20 spēles uz karti, sēklas 42–61):

| Aģents | Oficiālās kartes 1–3 | Karte 4 |
|---|---:|---:|
| Nejaušais | 0,03 | 0,05 |
| Artur Litvinov Q | 50,43 | 9,40 |
| E0 — relatīvās pazīmes | 18,37 | 4,95 |
| E1 — sienu redzamība (izvēlēts) | 20,47 | 11,30 |
| E2 — redzamība + garuma josla | 14,37 | 9,85 |

Izvēlēts E1 pēc validācijas mērķa: 20% oficiālo karšu vidējais un 80% kartes 4 vidējais. Turnīra sēklas netika izmantotas checkpointu izvēlei. Kartē 4 E1 nomira riņķojot 1/20 spēļu, Artūra aģents — 16/20; Artūra rezultātu pazemināja iesprūšana, nevis tikai sienu sadursmes. Seed 54 E1 apēda 12 ābolus, Artūra aģents — 1. Oficiālajā turnīrā Artūrs joprojām ir stiprāks: 50,43 pret 20,47 āboliem vidēji.

## Atskaites

Pilnā eksperimentu tabula, rezultāti un secinājumi: [report/report.html](report/report.html).
