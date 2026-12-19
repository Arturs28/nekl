# Sestdienas kursa projekti

## Iesniegtie darbi

Atjaunots 2026-12-19. **X** — darba faili ir repozitorijā, **–** — nav iesniegts, tukša rūtiņa — darbs vēl nav uzdots.
Tabula rāda tikai to, vai darbs ir iesniegts, nevis tā vērtējumu.
Piezīmēs zem tabulas norādīti arī liekie faili un tas, kas vēl jāizlabo.

| Students | Game of Life | Labirints | Tic-Tac-Toe | Blackjack | IMDB | Ceļa zīmes | Čūska |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| [Anastasija](https://github.com/anasteti4ka) | X | X | X | X |  |  |  |
| [Arturs](https://github.com/Arturs28) | X | X | X ² | X |  |  |  |
| [Atinava](https://github.com/Atinava) | X | X | – | – |  |  |  |
| [Elizabete](https://github.com/Elizabeeeth55) | X | – | X | X |  |  | X |
| [Jānis](https://github.com/Janis9012) | X | X | X | X |  |  |  |
| [Kitija](https://github.com/kb17182) | X ⁶ | – | X ³ | X |  |  |  |
| [Marta](https://github.com/medinika33-blip) | X | X | X | X |  |  | X |
| [Odrija](https://github.com/Odijs123) | X ⁵ | – | X | X |  |  |  |
| [Oskars](https://github.com/pullaoskars) | X | X | X ⁴ | X |  |  |  |
| [Vadims](https://github.com/vadimsnesteruks-spec) | X | X | X ¹ | X |  |  |  |

¹ Turnīra programmas idejas (katrs bots atsevišķā procesā, spēle un turnīrs vienā logā, spēļu pārskatīšana) pārņemtas oficiālajā `tic-tac-toe/tournament.py`. Lieks fails: `Tic tac Toe` (tukšs, bez paplašinājuma).

² Bots ir `ar_test1.py`, un `bot.py` to ielādē.

³ Ir savs grafiskais interfeiss `gui.py`. Gājiens dažreiz aizņem līdz 0,98 s, kas ir tuvu 1 s robežai. Rinda, kas bija pievienota kopīgajam `RULES.md`, izņemta.

⁴ Ir arī pārlūkā spēlējama versija (`index.html`, `game.js`, `style.css`).

⁵ Simulācijas loģika atdalīta no saskarnes (`life_model.py`), un tai ir testi (`test_life_model.py`); ir arī divu spēlētāju režīms.


⁶ Game of Life programma ir failā `bot.py`; labāks nosaukums būtu `game_of_life.py`.

Ja tavs darbs ir gatavs, bet tabulā nav atzīmēts, iesūti to ar Pull Request.

## Darbi

- **Game of Life** — Konveja šūnu simulācija ar grafisko saskarni un paša izdomātiem papildinājumiem. [Noteikumi](game-of-life/RULES.md) · [Apraksts](game-of-life/README.md)
- **Labirints** — programma, kas nolasa labirintu no teksta faila, atrod un parāda ceļu no sākuma līdz mērķim. [Noteikumi](maze/RULES.md) · [Apraksts](maze/README.md)
- **Tic-Tac-Toe** — bots 15 × 15 laukumam: uzvar 5 simboli pēc kārtas; pret katru botu var uzspēlēt arī pats. [Noteikumi](tic-tac-toe/RULES.md) · [Apraksts](tic-tac-toe/README.md)
- **Blackjack** — bots, kas izvēlas likmi un gājienus un sacenšas turnīrā ar citiem botiem. [Noteikumi](blackjack/RULES.md) · [Apraksts](blackjack/README.md)
- **IMDB** — modelis, kas pēc filmas atsauksmes teksta nosaka, vai tā ir pozitīva vai negatīva. [Noteikumi](imdb/RULES.md) · [Apraksts](imdb/README.md)
- **Ceļa zīmes** — neironu tīkls, kas attēlā atpazīst vienu no 43 ceļa zīmju klasēm. [Noteikumi](signs/RULES.md) · [Apraksts](signs/README.md)
- **Čūska** — čūska, kas spēlē pati un mācās no atalgojuma (Q-learning) kartēs ar sienām. [Noteikumi](snake/RULES.md) · [Apraksts](snake/README.md)

## Darba vides uzstādīšana

Vajag Windows datoru un savu repozitorija fork GitHub: `https://github.com/<tavs-lietotājs>/sestd`.

1. **Python.** Atver **Microsoft Store**, meklē „Python” un instalē jaunāko versiju (izdevējs *Python Software Foundation*).
   Pārbaudi: atver **PowerShell** un ieraksti `python --version`. Jāparādās versijai, piemēram, `Python 3.13.5`.
2. **Git.** Instalē Git for Windows no [git-scm.com](https://git-scm.com/download/win) ar noklusētajiem iestatījumiem.
3. **VS Code.** Instalē Visual Studio Code no [code.visualstudio.com](https://code.visualstudio.com/) vai no Microsoft Store.
4. **Klonēšana.** VS Code nospied Ctrl+Shift+P, izvēlies **Git: Clone**, ielīmē sava fork adresi
   `https://github.com/<tavs-lietotājs>/sestd.git` un kā vietu izvēlies mapi `Documents`. Kad VS Code piedāvā,
   atver klonēto mapi `Documents\sestd`. Ja jautā, vai uzticies mapes autoriem, atbildi **Yes**.
5. **Vārds un e-pasts.** VS Code atver termināli (**Terminal → New Terminal**) un klonētajā mapē ieraksti savu vārdu
   un e-pastu, ar kuru pieslēdzies GitHub:
   ```
   git config user.name "Vārds"
   git config user.email "tavs@epasts.lv"
   ```
   Bez šī VS Code neļaus taisīt commit. Iestatījums attiecas tikai uz šo mapi.
6. **Bibliotēkas.** Tajā pašā terminālī instalē uzdevumam vajadzīgās bibliotēkas,
   piemēram, `python -m pip install numpy`. Kuras vajag, rakstīts uzdevuma `RULES.md`.
7. **Paplašinājumi (pēc izvēles).** VS Code kreisajā malā atver **Extensions** (Ctrl+Shift+X):
   - **Python** (izdevējs Microsoft): programmu palaišanai un kļūdu rādīšanai;
   - **Claude Code** (Anthropic) vai **Codex** (OpenAI): AI palīgs, pēc instalēšanas pieslēdzies ar savu kontu.

## Kā iesniegt darbu

Strādā tikai savā mapē `<uzdevums>/<vārds_uzvārds>/` (prasības ir uzdevuma `RULES.md`).

1. VS Code kreisajā malā atver **Source Control** (Ctrl+Shift+G).
2. Pie saviem failiem nospied **+** (*Stage Changes*). Citu mapju un kopīgo failu izmaiņas nepievieno.
3. Augšā ieraksti īsu aprakstu, piemēram, „Tic-Tac-Toe bots”, un nospied **Commit**.
4. Nospied zilo pogu **Sync Changes**. Darbs nonāk tavā fork GitHub.
5. Sava fork GitHub lapā nospied **Contribute → Open pull request → Create pull request**.

Pirmo PR pasniedzējs pārbauda ar roku, nākamos sapludina automātiski, ja tiem nav konfliktu. Labojumus iesniedz tāpat:
commit un **Sync Changes**. Ja PR vēl nav sapludināts, tas papildinās pats, citādi atver jaunu PR.
Kopīgos failus (`README.md`, `RULES.md`, turnīra programmas, `.gitignore`) nemaini, un datus repozitorijā neliec.

## Jaunākā versija

Pirms katra darba ielādē jaunākos uzdevumus un citu darbus:

1. Sava fork GitHub lapā nospied **Sync fork → Update branch**.
2. VS Code **Source Control** nospied zilo pogu **Sync Changes** (vai terminālī ieraksti `git pull`).

Ja **Sync fork** ziņo par konfliktu un tavs darbs jau ir oficiālajā repozitorijā, izvēlies **Discard commits**.

## Jaunākā versija citā datorā

Ja strādā vairākos datoros, pirms darba otrā datorā ielādē jaunāko versiju no GitHub:

```
git fetch origin
git reset --hard origin/main
git clean -fd
```

Pēc šīm komandām mape būs tieši tāda pati kā `origin/main` GitHub.

**Uzmanību, šīs komandas neatgriezeniski izdzēš lokālās izmaiņas:**

- `git reset --hard` izdzēš visas nesaglabātās (ne-commit) izmaiņas failos, kas jau ir repozitorijā.
- `git reset --hard` izdzēš arī lokālos commit, kas nav aizsūtīti ar `git push`.
- `git clean -fd` izdzēš jaunus failus un mapes, kas vēl nav pievienoti ar `git add`, piemēram, tikko izveidotu `bot.py`.
- Faili, kas minēti `.gitignore` (dati mapē `data/`, `*.csv`, uztrenētie svari `*.pt` un `*.keras`, `.venv/`), paliek, jo `git clean` bez `-x` tos neaiztiek.

Pirms palaišanas pārbaudi, vai nekas netiks pazaudēts:

```
git status                  # nesaglabātās izmaiņas un jaunie faili
git log origin/main..HEAD   # lokālie commit, kas nav GitHub
git clean -nd               # ko izdzēstu git clean (neko nedzēš)
```

Ja kaut ko gribi paturēt, pirms aiziešanas no pirmā datora izpildi `git add`, `git commit` un `git push`,
vai arī noglabā izmaiņas ar `git stash -u` un vēlāk atjauno ar `git stash pop`.
