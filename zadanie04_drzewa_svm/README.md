# Klasyfikacja: drzewo decyzyjne i SVM

**Autorzy:** Maciej Moroz s32006, Paweł Kozłowski s30900
**Przedmiot:** NAI – Narzędzia Sztucznej Inteligencji

## Zadanie

Uczymy dwa klasyfikatory, **drzewo decyzyjne** i **SVM**, rozpoznawać klasę obiektu na podstawie jego cech. Pokazujemy metryki jakości, wizualizację danych, przykładowe wywołania i porównanie różnych **kerneli SVM**.

## Zbiory danych

| | Zbiór | Co klasyfikujemy | Link do danych |
|---|---|---|---|
| 1 | Banknote Authentication | banknot prawdziwy (0) czy fałszywy (1), 4 cechy | [CSV](https://raw.githubusercontent.com/jbrownlee/Datasets/master/banknote_authentication.csv) · [opis](https://archive.ics.uci.edu/dataset/267/banknote+authentication) |
| 2 | Rice (Cammeo and Osmancik) | odmiana ryżu: Cammeo (0) czy Osmancik (1), 7 cech | [CSV](https://archive.ics.uci.edu/static/public/545/data.csv) · [opis](https://archive.ics.uci.edu/dataset/545/rice+cammeo+and+osmancik) |

Program pobiera dane prosto z tych linków. Kopia danych jest w folderze `data/`.

## Przygotowanie środowiska

Najpierw zainstaluj Pythona 3: https://www.python.org/downloads/

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

**Windows:**

```bat
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

## Uruchomienie

```bash
python klasyfikacja.py
```

Program dla każdego zbioru: rysuje wykres danych (`banknote_wykres.png`, `rice_wykres.png`), uczy drzewo i SVM, wypisuje metryki, porównuje kernele SVM i klasyfikuje przykładowe dane.

## Pliki

- `klasyfikacja.py` – kod z opisem i dokumentacją,
- `PODSUMOWANIE.md` – wyniki i wnioski o kernelach,
- `banknote_wykres.png`, `rice_wykres.png` – wizualizacja danych,
- `data/` – kopia użytych danych,
- `screenshots/` – zrzuty ekranu z uruchomienia.

## Zrzuty ekranu z uruchomienia

**Zbiór 1: Banknote**

![Wynik dla Banknote](screenshots/banknote_wynik.png)

**Zbiór 2: Rice**

![Wynik dla Rice](screenshots/rice_wynik.png)

## Wizualizacja danych

![Banknote](banknote_wykres.png)
![Rice](rice_wykres.png)

## Źródła

- [Analysis of Depth of Entropy and GINI Index Based Decision Trees for Predicting Diabetes](https://jns.edu.al/wp-content/uploads/2024/01/M.UlqinakuA.Ktona-FINAL.pdf)
- [scikit-learn: drzewa decyzyjne](https://scikit-learn.org/stable/modules/tree.html)
- [scikit-learn: SVM](https://scikit-learn.org/stable/modules/svm.html)
