# Marta · Čūskas aizstāvēšana

[Rezultāti un eksperimenti](README.md) · [Grafiki](report/report.html)

## Kā īsi iepazīstināt ar darbu

Mana čūska 100 000 spēlēs apguva Q tabulu un vēl 3000 spēlēs mācījās ieturēt distanci no ķermeņa. Turnīra pārbaudē tā 60 spēlēs apēda 1215 ābolus jeb vidēji 20,25 spēlē. Manā kartē, kuru tā treniņā nebija redzējusi, tā apēda vidēji 20,00 ābolus.

### Kā čūska iemācījās sevi retāk iesprostot?

No 36 sākotnējām sadursmēm ar ķermeni 35 gadījumos pēdējā gājienā visi trīs virzieni jau bija bloķēti. Tādēļ atsevišķā tabulā uzkrāju pieredzi par vietu ap nākamo šūnu. Papildu treniņā ar ε = 0,02 ieskaitīju −1,5 par atrašanos blakus ķermenim, izlaižot kaklu un kustīgo astes galu. Sadursmes sodu daļēji attiecināju arī uz pieciem iepriekšējiem gājieniem. Izvēloties darbību, Q vērtībai pieskaitu seškāršu vidējo apgūto korekciju. Svaru izvēlējos atsevišķās pārbaudes spēlēs.

Pēc šī treniņa sadursmes ar ķermeni samazinājās līdz 31, tomēr trīs spēles beidzās pie ārējās malas.

## 1. Ko nozīmē katrs loceklis Q atjaunošanas formulā?

`Q(s,a) ← Q(s,a) + α · (r + γ · max Q(s′,a′) − Q(s,a))`

| Apzīmējums | Nozīme manā programmā |
|---|---|
| s | Pašreizējais stāvoklis, ko apraksta 14 pazīmes. |
| a | Izvēlētā darbība. 0 ir taisni, 1 pa labi, 2 pa kreisi. |
| Q(s,a) | Novērtējums, cik lielu kopējo atalgojumu var sagaidīt, sākot ar šo darbību. |
| r | Tūlītējais atalgojums. Par ābolu +10, par nāvi −10, par parastu soli −0,01. |
| s′ un a′ | Nākamais stāvoklis un kāda no tajā iespējamajām darbībām. |
| max Q(s′,a′) | Lielākā no trim nākamā stāvokļa darbību vērtībām. Spēles beigās nākotnes ieguldījums ir 0. |
| γ = 0,9 | Nosaka, cik lielu svaru piešķiru nākotnes atalgojumam. |
| α = 0,1 | Katrā solī izlaboju 10 % no starpības starp jauno mērķi un veco vērtību. |
| ← | Aprēķināto vērtību ierakstu tabulā vecās vietā. |

**Piemērs.** Ja darbības vērtība bija 2 un pēc šīs darbības čūska iet bojā, mērķis ir −10. Kļūda ir −10 − 2 = −12. Jaunā vērtība ir 2 + 0,1 × (−12) = **0,8**. Tādēļ viens slikts gājiens samazina darbības vērtību, bet to neaizliedz.

Kodā šo aprēķinu veic `training_steps` failā `train.py`. Mainīgais `target` ir mērķis, un `values[action]` ir izvēlētās darbības vērtība.

## 2. Kas notiek, ja ε visu laiku ir 0 vai 1?

- **ε = 0.** Čūska vienmēr izvēlas darbību ar lielāko pašreizējo vērtību. Vienādu vērtību gadījumā tā izlozē vienu no labākajām. Tā var iestrēgt pie pirmā veiksmīgā risinājuma un neizmēģināt labāku.
- **ε = 1.** Katra darbība ir nejauša. Q tabula treniņā joprojām mainās, bet izvēloties gājienu čūska šīs zināšanas neizmanto.
- **Manā treniņā ε = 0,1.** Aptuveni 10 % soļu izvēlos nejauši. Pārējos soļos izmantoju Q tabulu. Turnīrā izpēti izslēdzu un tabulu nemainu.

Salīdzinot divus 30 000 spēļu treniņus ar 11 pazīmēm, fiksēts ε deva 13,68 ābolus, bet lineāra samazināšana no 1 līdz 0,01 deva 11,58. Tas raksturo šo eksperimentu.

## 3. Kāpēc bāzes aģents kartēs ar sienām spēlē sliktāk?

Bāzes aģents trenējās tikai pirmajā kartē. Tā 11 pazīmes apraksta trīs tūlītējās briesmas, četrus kustības virzienus un četras ābola puses. Ja ābols ir priekšā un tuvākā šūna ir brīva, aģents var uztvert divas situācijas vienādi, lai gan vienā no tām divus soļus tālāk ir siena. Abām situācijām tiek izmantota viena Q tabulas rinda.

Bāzes rezultāts bija 23,90 pirmajā kartē un 3,80 otrajā. Pievienoju trīs pazīmes par šķēršļiem divu šūnu attālumā un trenēju aģentu trīs kartēs. Ar 14 pazīmēm 30 000 spēļu treniņš deva vidēji 9,45 ābolus turnīrā, bet 100 000 spēļu treniņš deva 15,23.

### Kā čūska apguva kartes malas?

Treniņā katram izvēlētajam virzienam uzskaitu attālumu līdz ārējai rindai vai kolonnai. Vienā grupā apvienoju attālumus no trim šūnām. Pēc sadursmes ar ārējo malu attiecīgajā grupā ieskaitu −10, citos soļos 0. Grupas vidējais dod sākuma vērtību darbībai, kad čūska pirmoreiz sastop jaunu stāvokli. Tālāk vērtību precizē parastā Q formula.

Attālums palīdz aizpildīt jaunas tabulas rindas treniņā. Turnīrā `act` izmanto 14 pazīmes un jau saglabātās vērtības. Pirmajās 1000 treniņa spēlēs ārējās malas sadursmju skaits saruka no 355 līdz 285. Abām 100 000 spēļu versijām 60 turnīra spēlēs bija 0 šādu sadursmju. Tas negarantē, ka citās spēlēs sadursmju nebūs.

## 4. Kāpēc Q tabula nederētu, ja stāvoklis būtu viss laukums?

Pat ja katru no 178 brīvajām šūnām manā kartē aprakstītu tikai kā aizņemtu vai tukšu, teorētiski būtu 2¹⁷⁸ bitu kombināciju. Tikai daļa atbilst derīgām čūskas pozīcijām. Vēl būtu jāapraksta ābola vieta, galva un ķermeņa secība. Precīzi vienāds laukums atkārtotos reti, tāpēc būtu grūti uzkrāt pieredzi katram stāvoklim.

Ar 14 binārām pazīmēm ir ne vairāk kā 2¹⁴ = 16 384 kombinācijas. Manā gala tabulā ir 2031 sastapts stāvoklis un 6093 darbību vērtības. Kompromiss ir tāds, ka dažādi laukumi var izskatīties vienādi pēc pazīmēm.

## 5. Ar ko atšķiras čūska, kas mācās, no BFS?

BFS jeb meklēšana platumā apskata sasniedzamās šūnas pa attāluma līmeņiem. Fiksētā kartē, kur katrs solis maksā vienādi, tā var atrast īsāko ceļu līdz sasniedzamam ābolam. Kustīgas astes un turpmākās izdzīvošanas novērtēšanai ar šādu statisku karti vien nepietiek.

Mana čūska izmēģina darbības un pēc saņemtā atalgojuma uzkrāj pieredzi. Spēles laikā tā salīdzina trīs koriģētās vērtības un izvēlas labāko darbību. Tā negarantē īsāko ceļu. Piemēram, trešajā kartē 11 no 20 spēlēm beidzās, jo čūska pārāk ilgi neatrada ābolu. Aģents BFS neizmanto.
