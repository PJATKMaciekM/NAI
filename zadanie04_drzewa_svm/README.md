# Klasyfikacja: drzewo decyzyjne i SVM

**Autorzy:** Maciej Moroz s32006, Paweł Kozłowski s30900
**Przedmiot:** NAI – Narzędzia Sztucznej Inteligencji

## Zadanie

Uczymy dwa klasyfikatory, **drzewo decyzyjne** i **SVM**, rozpoznawać klasę obiektu na podstawie jego cech. Porównujemy ich wyniki, pokazujemy metryki jakości i sprawdzamy, jak różne **kernele SVM** wpływają na wynik.

## Zbiory danych

| | Zbiór | Co klasyfikujemy | Cechy | Link do danych |
|---|---|---|---|---|
| 1 | Banknote Authentication | banknot prawdziwy czy fałszywy | 4 (liczby policzone ze zdjęcia banknotu) | [CSV](https://raw.githubusercontent.com/jbrownlee/Datasets/master/banknote_authentication.csv) · [opis](https://archive.ics.uci.edu/dataset/267/banknote+authentication) |
| 2 | Rice (Cammeo and Osmancik) | odmiana ryżu: Cammeo czy Osmancik | 7 (wymiary i kształt ziarna) | [CSV](https://archive.ics.uci.edu/static/public/545/data.csv) · [opis](https://archive.ics.uci.edu/dataset/545/rice+cammeo+and+osmancik) |

Przy pierwszym uruchomieniu program pobiera dane z internetu i zapisuje kopię w folderze `data/`.

## Co robi program

Dla każdego zbioru po kolei:
1. wczytuje dane,
2. rysuje wykres danych (`wykresy/<zbiór>_dane.png`),
3. uczy drzewo decyzyjne i SVM, wypisuje metryki (accuracy, precision, recall, f1, macierz pomyłek),
4. porównuje drzewa z kryterium **gini** i **entropy** dla różnych głębokości (nawiązanie do artykułu z materiałów),
5. porównuje kernele SVM (`linear`, `poly`, `rbf`, `sigmoid`) z różnymi parametrami (`C`, `degree`, `gamma`),
6. klasyfikuje kilka przykładowych, nowych obiektów.

## Przygotowanie środowiska

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Uruchomienie

```bash
python klasyfikacja.py
```

Wyniki pojawiają się w terminalu, wykresy w folderze `wykresy/`, a tabele z porównaniem kerneli w folderze `wyniki/`.

## Pliki

- `klasyfikacja.py` – cały kod z opisem i dokumentacją,
- `PODSUMOWANIE.md` – wnioski: jak kernele i ich parametry wpływają na wyniki,
- `wykresy/` – wizualizacja danych, drzewa, macierze pomyłek, granice decyzyjne kerneli,
- `wyniki/` – tabele z porównaniem kerneli,
- `data/` – kopie użytych zbiorów danych,
- `screenshots/` – zrzuty ekranu z uruchomienia programu.

## Źródła

- [Analysis of Depth of Entropy and GINI Index Based Decision Trees for Predicting Diabetes](https://jns.edu.al/wp-content/uploads/2024/01/M.UlqinakuA.Ktona-FINAL.pdf)
- [Standard Machine Learning Datasets](https://machinelearningmastery.com/standard-machine-learning-datasets/)
- [scikit-learn: drzewa decyzyjne](https://scikit-learn.org/stable/modules/tree.html)
- [scikit-learn: SVM](https://scikit-learn.org/stable/modules/svm.html)
