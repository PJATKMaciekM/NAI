r"""
# r znaczy „raw”, czyli surowy tekst

Klasyfikacja - drzewo decyzyjne i SVM.

Opis problemu:
    Program uczy dwa klasyfikatory (drzewo decyzyjne i SVM) rozpoznawać,
    do której klasy należy obiekt, na podstawie jego cech (liczb).
    Robimy to na dwóch zbiorach danych:

    1. Banknote Authentication - czy banknot jest prawdziwy, czy fałszywy.
       Cechy (4): variance, skewness, curtosis, entropy
       (liczby policzone ze zdjęcia banknotu).
       Klasa: 0 = prawdziwy, 1 = fałszywy.
       Link: https://raw.githubusercontent.com/jbrownlee/Datasets/master/banknote_authentication.csv
       Opis: https://archive.ics.uci.edu/dataset/267/banknote+authentication

    2. Rice (Cammeo and Osmancik) - która to odmiana ryżu.
       Cechy (7): wymiary i kształt ziarna (powierzchnia, obwód, długość, szerokość...).
       Klasa: Cammeo albo Osmancik.
       Link: https://archive.ics.uci.edu/static/public/545/data.csv
       Opis: https://archive.ics.uci.edu/dataset/545/rice+cammeo+and+osmancik

Co robi program (po kolei, dla każdego zbioru):
    1. wczytuje dane z internetu (i zapisuje kopię w folderze data/),
    2. rysuje wykres danych (folder wykresy/),
    3. uczy drzewo decyzyjne i SVM, pokazuje metryki jakości,
    4. porównuje drzewo z kryterium gini i entropy (jak w artykule),
    5. porównuje różne kernele SVM z różnymi parametrami,
    6. klasyfikuje kilka przykładowych, nowych obiektów.

Autorzy:
    - Paweł Kozłowski, Maciej Moroz

Źródła (materiały prowadzącego):
    - Analysis of Depth of Entropy and GINI Index Based Decision Trees for Predicting Diabetes:
      https://jns.edu.al/wp-content/uploads/2024/01/M.UlqinakuA.Ktona-FINAL.pdf
    - Lista zbiorów danych: https://machinelearningmastery.com/standard-machine-learning-datasets/
    - Dokumentacja scikit-learn: https://scikit-learn.org/stable/modules/tree.html
      oraz https://scikit-learn.org/stable/modules/svm.html

Przygotowanie środowiska:
    0. Zainstaluj Pythona 3: https://www.python.org/downloads/
    macOS / Linux:
        python3 -m venv .venv
        source .venv/bin/activate
        pip install -r requirements.txt
    Windows:
        python -m venv .venv
        .venv\Scripts\activate
        pip install -r requirements.txt
    # venv = osobne środowisko z bibliotekami dla projektu, żeby wersje się nie gryzły
    # activate = włącza to środowisko w terminalu
    # requirements.txt = lista bibliotek: numpy, pandas, scikit-learn, matplotlib

Uruchomienie:
    python klasyfikacja.py
    # wyniki są w terminalu, wykresy w folderze wykresy/
"""

import os
# os = praca z plikami i folderami (sprawdzanie, czy plik istnieje, tworzenie folderu)

import numpy as np
# numpy = obliczenia na liczbach i tablicach (tu: siatka punktów do wykresu)

import pandas as pd
# pandas = tabele danych (jak Excel w Pythonie); pd to skrót nazwy

import matplotlib
matplotlib.use("Agg")
# "Agg" = rysujemy wykresy prosto do plików PNG, bez otwierania okien

import matplotlib.pyplot as plt
# pyplot = rysowanie wykresów

from sklearn.model_selection import train_test_split
# dzieli dane na część do nauki (trening) i część do sprawdzania (test)

from sklearn.preprocessing import StandardScaler
# skaluje cechy, żeby miały podobną wielkość (SVM tego potrzebuje)

from sklearn.pipeline import make_pipeline
# łączy kilka kroków w jeden model, np. „najpierw skaluj, potem SVM”

from sklearn.tree import DecisionTreeClassifier, plot_tree
# drzewo decyzyjne i funkcja do jego narysowania

from sklearn.svm import SVC
# SVM (Support Vector Machine) do klasyfikacji; SVC = Support Vector Classifier

from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)
# metryki jakości: trafność, raport (precision/recall/f1), macierz pomyłek


# ---------------------------------------------------------------------------
# USTAWIENIA
# ---------------------------------------------------------------------------

BANKNOTE_URL = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/banknote_authentication.csv"
RICE_URL = "https://archive.ics.uci.edu/static/public/545/data.csv"
# linki do danych (wymóg zadania: link do danych ma być też w kodzie)

FOLDER = os.path.dirname(os.path.abspath(__file__))
# folder, w którym leży ten plik; dzięki temu program działa z każdego miejsca

LOSOWOSC = 42
# random_state: ta sama liczba = przy każdym uruchomieniu ten sam podział danych
# i te same wyniki (inaczej liczby trochę by się zmieniały)


# ---------------------------------------------------------------------------
# 1. WCZYTYWANIE DANYCH
# ---------------------------------------------------------------------------

def wczytaj_csv(url, nazwa_pliku, **opcje):
    """
    Wczytuje plik CSV z internetu i zapisuje jego kopię w folderze data/.
    Jeśli kopia już jest na dysku, czyta ją z dysku (szybciej i bez internetu).

    Parameters:
        url (str): link do pliku CSV w internecie
        nazwa_pliku (str): nazwa kopii w folderze data/, np. "rice.csv"
        **opcje: dodatkowe ustawienia dla pd.read_csv (np. header=None)

    Returns:
        pandas.DataFrame: wczytana tabela z danymi
    """
    sciezka = os.path.join(FOLDER, "data", nazwa_pliku)
    # pełna ścieżka do kopii, np. .../zadanie04_drzewa_svm/data/rice.csv

    if os.path.exists(sciezka):
        return pd.read_csv(sciezka)
        # kopia już jest, więc czytamy ją z dysku (zapisaliśmy ją z nagłówkiem)

    dane = pd.read_csv(url, **opcje)
    # pobieramy dane z internetu prosto do tabeli

    os.makedirs(os.path.join(FOLDER, "data"), exist_ok=True)
    dane.to_csv(sciezka, index=False)
    # zapisujemy kopię; index=False = bez dodatkowej kolumny z numerami wierszy
    return dane


def wczytaj_banknote():
    """
    Wczytuje zbiór Banknote Authentication.

    Returns:
        tuple: (X, y, nazwy_klas)
            X (DataFrame): 4 cechy banknotu
            y (Series): klasa, 0 = prawdziwy, 1 = fałszywy
            nazwy_klas (list): opisy klas do wyświetlania
    """
    kolumny = ["variance", "skewness", "curtosis", "entropy", "klasa"]
    dane = wczytaj_csv(BANKNOTE_URL, "banknote.csv", header=None, names=kolumny)
    # plik z internetu nie ma nagłówka (header=None), więc sami nadajemy nazwy kolumn

    X = dane.drop(columns="klasa")
    # X = cechy (wszystko oprócz klasy)
    y = dane["klasa"]
    # y = odpowiedź, którą model ma nauczyć się przewidywać
    return X, y, ["prawdziwy", "fałszywy"]


def wczytaj_rice():
    """
    Wczytuje zbiór Rice (Cammeo and Osmancik).

    Returns:
        tuple: (X, y, nazwy_klas)
            X (DataFrame): 7 cech ziarna ryżu
            y (Series): klasa, 0 = Cammeo, 1 = Osmancik
            nazwy_klas (list): opisy klas do wyświetlania
    """
    dane = wczytaj_csv(RICE_URL, "rice.csv")
    # ten plik ma nagłówek, więc nazwy kolumn są już w środku

    X = dane.drop(columns="Class")
    y = (dane["Class"] == "Osmancik").astype(int)
    # zamieniamy tekst na liczby: Cammeo -> 0, Osmancik -> 1
    # (True/False zamieniamy na 1/0 przez astype(int))
    return X, y, ["Cammeo", "Osmancik"]


# ---------------------------------------------------------------------------
# 2. WIZUALIZACJA DANYCH
# ---------------------------------------------------------------------------

def narysuj_dane(X, y, nazwy_klas, cecha_x, cecha_y, nazwa):
    """
    Rysuje wykres punktowy dwóch cech; każda klasa innym kolorem.
    Zapisuje go do folderu wykresy/.

    Parameters:
        X (DataFrame): cechy
        y (Series): klasy (0/1)
        nazwy_klas (list): opisy klas do legendy
        cecha_x (str): nazwa cechy na osi X
        cecha_y (str): nazwa cechy na osi Y
        nazwa (str): nazwa zbioru, używana w tytule i nazwie pliku
    """
    plt.figure(figsize=(7, 5))
    # nowy, pusty wykres o rozmiarze 7 x 5 cali

    for numer, opis in enumerate(nazwy_klas):
        # enumerate daje parę: numer klasy (0, 1) i jej opis
        punkty = X[y == numer]
        # wybieramy tylko wiersze z tej klasy
        plt.scatter(punkty[cecha_x], punkty[cecha_y], s=10, alpha=0.6, label=opis)
        # scatter = punkty; s = wielkość, alpha = przezroczystość

    plt.xlabel(cecha_x)
    plt.ylabel(cecha_y)
    plt.title(f"{nazwa}: {cecha_x} vs {cecha_y}")
    plt.legend()
    zapisz_wykres(f"{nazwa}_dane.png")


def zapisz_wykres(nazwa_pliku):
    """
    Zapisuje aktualny wykres do folderu wykresy/ i go zamyka.

    Parameters:
        nazwa_pliku (str): nazwa pliku PNG, np. "rice_dane.png"
    """
    os.makedirs(os.path.join(FOLDER, "wykresy"), exist_ok=True)
    sciezka = os.path.join(FOLDER, "wykresy", nazwa_pliku)
    plt.tight_layout()
    # tight_layout = żeby podpisy się nie ucinały
    plt.savefig(sciezka, dpi=120)
    plt.close()
    # zamykamy wykres, żeby kolejne rysowały się od zera
    print(f"   [wykres zapisany: wykresy/{nazwa_pliku}]")
