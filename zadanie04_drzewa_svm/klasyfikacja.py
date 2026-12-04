r"""
Klasyfikacja - drzewo decyzyjne i SVM.

Opis problemu:
    Uczymy dwa klasyfikatory (drzewo decyzyjne i SVM) rozpoznawać klasę obiektu
    na podstawie jego cech (liczb). Robimy to na dwóch zbiorach danych:

    1. Banknote - czy banknot jest prawdziwy (0), czy fałszywy (1).
       4 cechy policzone ze zdjęcia banknotu.
       Dane: https://raw.githubusercontent.com/jbrownlee/Datasets/master/banknote_authentication.csv

    2. Rice - odmiana ryżu: Cammeo albo Osmancik.
       7 cech opisujących kształt ziarna.
       Dane: https://archive.ics.uci.edu/static/public/545/data.csv

Autorzy:
    - Paweł Kozłowski, Maciej Moroz

Źródła:
    - https://jns.edu.al/wp-content/uploads/2024/01/M.UlqinakuA.Ktona-FINAL.pdf
    - https://scikit-learn.org/stable/modules/tree.html
    - https://scikit-learn.org/stable/modules/svm.html

Przygotowanie środowiska:
    0. Zainstaluj Pythona 3: https://www.python.org/downloads/
    macOS / Linux:
        python3 -m venv .venv
        source .venv/bin/activate
        python -m pip install -r requirements.txt
    Windows:
        python -m venv .venv
        .venv\Scripts\activate
        python -m pip install -r requirements.txt
    # venv = osobne środowisko z bibliotekami dla projektu
    # requirements.txt = lista bibliotek: pandas, scikit-learn, matplotlib

Uruchomienie:
    python klasyfikacja.py
"""

import pandas as pd
# pandas = tabele z danymi (jak Excel w Pythonie)
import matplotlib.pyplot as plt
# rysowanie wykresów
from sklearn.model_selection import train_test_split
# dzieli dane na część do nauki i część do sprawdzania
from sklearn.tree import DecisionTreeClassifier
# drzewo decyzyjne
from sklearn.svm import SVC
# SVM do klasyfikacji
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
# make_pipeline + StandardScaler = „najpierw wyrównaj skalę cech, potem SVM”
from sklearn.metrics import classification_report, confusion_matrix
# metryki jakości klasyfikacji

BANKNOTE_URL = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/banknote_authentication.csv"
RICE_URL = "https://archive.ics.uci.edu/static/public/545/data.csv"
# linki do danych (wymóg zadania: link ma być też w kodzie)


def wczytaj_banknote():
    """
    Wczytuje zbiór Banknote z internetu.

    Returns:
        tuple: X (cechy), y (klasa: 0 = prawdziwy, 1 = fałszywy)
    """
    kolumny = ["variance", "skewness", "curtosis", "entropy", "klasa"]
    dane = pd.read_csv(BANKNOTE_URL, header=None, names=kolumny)
    # plik nie ma nagłówka, więc sami nadajemy nazwy kolumn
    X = dane.drop(columns="klasa")
    # X = cechy, czyli wszystko oprócz klasy
    y = dane["klasa"]
    # y = odpowiedź, którą model ma nauczyć się zgadywać
    return X, y


def wczytaj_rice():
    """
    Wczytuje zbiór Rice z internetu.

    Returns:
        tuple: X (cechy), y (klasa: 0 = Cammeo, 1 = Osmancik)
    """
    dane = pd.read_csv(RICE_URL)
    X = dane.drop(columns="Class")
    y = (dane["Class"] == "Osmancik").astype(int)
    # zamieniamy tekst na liczbę: Cammeo -> 0, Osmancik -> 1
    return X, y


def narysuj(X, y, cecha_x, cecha_y, nazwa):
    """
    Wizualizacja danych: wykres punktowy dwóch cech, kolor = klasa.
    Zapisuje wykres do pliku <nazwa>_wykres.png.

    Parameters:
        X (DataFrame): cechy
        y (Series): klasy
        cecha_x, cecha_y (str): nazwy cech na osiach
        nazwa (str): nazwa zbioru
    """
    plt.scatter(X[cecha_x], X[cecha_y], c=y, cmap="coolwarm", s=8)
    # c=y = kolor punktu zależy od klasy (niebieski = 0, czerwony = 1)
    plt.xlabel(cecha_x)
    plt.ylabel(cecha_y)
    plt.title(f"{nazwa}: niebieski = klasa 0, czerwony = klasa 1")
    plt.savefig(f"{nazwa}_wykres.png")
    plt.close()
    print(f"Zapisano wykres: {nazwa}_wykres.png")


def naucz_i_ocen(X, y):
    """
    Uczy drzewo decyzyjne i SVM, potem wypisuje ich metryki jakości.

    Parameters:
        X (DataFrame): cechy
        y (Series): klasy

    Returns:
        tuple: nauczone modele (drzewo, svm) oraz podzielone dane
    """
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    # 80% danych do nauki, 20% do sprawdzenia
    # random_state=42 = za każdym razem ten sam podział, więc te same wyniki

    drzewo = DecisionTreeClassifier(max_depth=4, random_state=42)
    # max_depth=4 = drzewo zada najwyżej 4 pytania po kolei
    svm = make_pipeline(StandardScaler(), SVC(kernel="rbf"))
    # SVM liczy odległości, więc najpierw wyrównujemy skalę cech

    for nazwa, model in [("DRZEWO DECYZYJNE", drzewo), ("SVM", svm)]:
        model.fit(X_train, y_train)
        # fit = nauka na danych treningowych
        przewidziane = model.predict(X_test)
        # predict = model zgaduje klasy danych, których nie widział
        print(f"\n--- {nazwa} ---")
        print(classification_report(y_test, przewidziane, digits=3))
        # accuracy = ile % odpowiedzi trafnych
        # precision = ile z oznaczonych jako klasa X naprawdę jest X
        # recall = ile wszystkich X model znalazł
        print("Macierz pomyłek (wiersz = prawda, kolumna = odpowiedź modelu):")
        print(confusion_matrix(y_test, przewidziane))
        # na przekątnej są trafienia, poza nią pomyłki

    return drzewo, svm, X_train, X_test, y_train, y_test


def porownaj_kernele(X_train, X_test, y_train, y_test):
    """
    Uczy SVM z różnymi kernelami i parametrami, wypisuje trafność każdego.

    kernel = kształt granicy między klasami:
        linear  - prosta linia
        poly    - krzywa (degree = stopień wielomianu)
        rbf     - dowolnie wygięta granica (gamma = jak mocno się wygina)
        sigmoid - granica w kształcie funkcji sigmoidalnej
    C = jak mocno karzemy pomyłki (duże C = model chce trafić każdy punkt)

    Parameters:
        X_train, X_test, y_train, y_test: dane podzielone na trening i test
    """
    ustawienia = [
        {"kernel": "linear", "C": 1},
        {"kernel": "poly", "degree": 2},
        {"kernel": "poly", "degree": 3},
        {"kernel": "rbf", "C": 1},
        {"kernel": "rbf", "C": 100},
        {"kernel": "rbf", "gamma": 10},
        {"kernel": "sigmoid"},
    ]
    print("\n--- PORÓWNANIE KERNELI SVM (trafność: trening / test) ---")
    for parametry in ustawienia:
        model = make_pipeline(StandardScaler(), SVC(**parametry))
        # **parametry wstawia słownik jako argumenty, np. SVC(kernel="rbf", C=100)
        model.fit(X_train, y_train)
        trening = model.score(X_train, y_train)
        test = model.score(X_test, y_test)
        # score = trafność; duża różnica trening vs test = uczenie się na pamięć
        print(f"{str(parametry):35} -> {trening:.1%} / {test:.1%}")


def sprawdz_przyklady(drzewo, svm, przyklady, kolumny):
    """
    Wywołanie klasyfikatorów dla przykładowych, nowych danych.

    Parameters:
        drzewo, svm: nauczone modele
        przyklady (list): lista obiektów, każdy to lista liczb (cech)
        kolumny (list): nazwy cech
    """
    print("\n--- PRZYKŁADOWE DANE -> drzewo / SVM ---")
    tabela = pd.DataFrame(przyklady, columns=kolumny)
    for przyklad, d, s in zip(przyklady, drzewo.predict(tabela), svm.predict(tabela)):
        print(f"{przyklad} -> drzewo: klasa {d}, SVM: klasa {s}")


def main():
    """Uruchamia cały scenariusz dla obu zbiorów danych."""
    print("========== ZBIÓR 1: BANKNOTE (0 = prawdziwy, 1 = fałszywy) ==========")
    X, y = wczytaj_banknote()
    narysuj(X, y, "variance", "skewness", "banknote")
    drzewo, svm, X_train, X_test, y_train, y_test = naucz_i_ocen(X, y)
    porownaj_kernele(X_train, X_test, y_train, y_test)
    sprawdz_przyklady(drzewo, svm, [
        [3.6, 8.7, -2.8, -0.4],
        [-2.5, -6.0, 6.5, 0.5],
    ], list(X.columns))

    print("\n========== ZBIÓR 2: RICE (0 = Cammeo, 1 = Osmancik) ==========")
    X, y = wczytaj_rice()
    narysuj(X, y, "Major_Axis_Length", "Minor_Axis_Length", "rice")
    drzewo, svm, X_train, X_test, y_train, y_test = naucz_i_ocen(X, y)
    porownaj_kernele(X_train, X_test, y_train, y_test)
    sprawdz_przyklady(drzewo, svm, [
        [15000, 520, 225, 86, 0.92, 15300, 0.58],
        [11000, 420, 175, 81, 0.88, 11300, 0.66],
    ], list(X.columns))


if __name__ == "__main__":
    main()
