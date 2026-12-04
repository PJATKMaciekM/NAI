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


# ---------------------------------------------------------------------------
# 3. NAUKA I METRYKI
# ---------------------------------------------------------------------------

def pokaz_metryki(model, X_test, y_test, nazwy_klas, tytul, nazwa_pliku):
    """
    Wypisuje metryki jakości modelu i zapisuje macierz pomyłek jako wykres.

    Metryki:
        accuracy  - jaki procent odpowiedzi był trafny,
        precision - z obiektów oznaczonych jako dana klasa, ile naprawdę nią było,
        recall    - z wszystkich obiektów danej klasy, ile model znalazł,
        f1-score  - średnia z precision i recall.

    Parameters:
        model: nauczony klasyfikator
        X_test (DataFrame): cechy danych testowych
        y_test (Series): prawdziwe klasy danych testowych
        nazwy_klas (list): opisy klas
        tytul (str): nagłówek wypisywany w terminalu
        nazwa_pliku (str): nazwa pliku z macierzą pomyłek

    Returns:
        float: accuracy (trafność) modelu na danych testowych
    """
    przewidziane = model.predict(X_test)
    # model zgaduje klasy dla danych, których NIE widział przy nauce

    trafnosc = accuracy_score(y_test, przewidziane)
    print(f"\n--- {tytul} ---")
    print(f"Accuracy (trafność): {trafnosc:.2%}")
    # :.2% = wypisz jako procent z 2 miejscami po przecinku

    print(classification_report(y_test, przewidziane, target_names=nazwy_klas, digits=3))
    # gotowa tabelka z precision, recall i f1 dla każdej klasy

    print("Macierz pomyłek (wiersze = prawda, kolumny = odpowiedź modelu):")
    print(confusion_matrix(y_test, przewidziane))
    # na przekątnej są trafienia, poza przekątną pomyłki

    ConfusionMatrixDisplay.from_predictions(y_test, przewidziane, display_labels=nazwy_klas, cmap="Blues")
    plt.title(tytul)
    zapisz_wykres(nazwa_pliku)
    return trafnosc


def naucz_i_ocen(X, y, nazwy_klas, nazwa):
    """
    Dzieli dane na trening i test, uczy drzewo decyzyjne i SVM,
    pokazuje ich metryki i rysuje drzewo.

    Parameters:
        X (DataFrame): cechy
        y (Series): klasy
        nazwy_klas (list): opisy klas
        nazwa (str): nazwa zbioru (do tytułów i plików)

    Returns:
        tuple: (drzewo, svm, X_train, X_test, y_train, y_test)
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=LOSOWOSC, stratify=y)
    # 80% danych do nauki, 20% do sprawdzenia
    # stratify=y = w obu częściach są takie same proporcje klas
    print(f"Dane: {len(X)} obiektów, {X.shape[1]} cech "
          f"(trening: {len(X_train)}, test: {len(X_test)})")

    # --- drzewo decyzyjne ---
    drzewo = DecisionTreeClassifier(max_depth=4, random_state=LOSOWOSC)
    # max_depth=4 = drzewo zada najwyżej 4 pytania po kolei;
    # płytkie drzewo jest czytelne i mniej „uczy się na pamięć”
    drzewo.fit(X_train, y_train)
    # fit = nauka na danych treningowych
    pokaz_metryki(drzewo, X_test, y_test, nazwy_klas,
                  f"{nazwa}: drzewo decyzyjne", f"{nazwa}_macierz_drzewo.png")

    plt.figure(figsize=(16, 8))
    plot_tree(drzewo, feature_names=list(X.columns), class_names=nazwy_klas,
              filled=True, rounded=True, fontsize=7)
    # rysuje drzewo: w każdym węźle widać pytanie, np. "variance <= 0.32"
    plt.title(f"{nazwa}: drzewo decyzyjne (max_depth=4)")
    zapisz_wykres(f"{nazwa}_drzewo.png")

    # --- SVM ---
    svm = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1))
    # najpierw StandardScaler (wyrównuje skalę cech), potem SVM z kernelem rbf
    # SVM liczy odległości, więc bez skalowania duża cecha (np. Area ~ 12000)
    # „zagłuszyłaby” małą (np. Extent ~ 0,6)
    svm.fit(X_train, y_train)
    pokaz_metryki(svm, X_test, y_test, nazwy_klas,
                  f"{nazwa}: SVM (kernel rbf)", f"{nazwa}_macierz_svm.png")

    return drzewo, svm, X_train, X_test, y_train, y_test


# ---------------------------------------------------------------------------
# 4. DRZEWO: GINI vs ENTROPY (nawiązanie do artykułu)
# ---------------------------------------------------------------------------

def porownaj_drzewa(X_train, X_test, y_train, y_test):
    """
    Porównuje drzewa z kryterium gini i entropy dla różnych głębokości.
    Kryterium to sposób, w jaki drzewo wybiera najlepsze pytanie (podział).
    W artykule z materiałów autorzy porównują dokładnie te dwa kryteria.

    Parameters:
        X_train, X_test (DataFrame): cechy do nauki i do testu
        y_train, y_test (Series): klasy do nauki i do testu
    """
    print("\nDrzewo: kryterium i głębokość -> trafność (trening / test)")
    for kryterium in ["gini", "entropy"]:
        for glebokosc in [2, 4, 8, None]:
            # None = bez limitu, drzewo rośnie, aż wszystko „zapamięta”
            drzewo = DecisionTreeClassifier(criterion=kryterium, max_depth=glebokosc,
                                            random_state=LOSOWOSC)
            drzewo.fit(X_train, y_train)
            trening = drzewo.score(X_train, y_train)
            test = drzewo.score(X_test, y_test)
            # score = accuracy; liczymy na treningu i na teście:
            # duża różnica (np. 100% vs 90%) = overfitting (uczenie się na pamięć)
            print(f"   {kryterium:8} max_depth={str(glebokosc):4} -> {trening:.2%} / {test:.2%}")


# ---------------------------------------------------------------------------
# 5. SVM: RÓŻNE KERNELE I PARAMETRY
# ---------------------------------------------------------------------------

USTAWIENIA_SVM = [
    {"kernel": "linear", "C": 0.1},
    {"kernel": "linear", "C": 10},
    {"kernel": "poly", "degree": 2, "C": 1},
    {"kernel": "poly", "degree": 3, "C": 1},
    {"kernel": "rbf", "gamma": 0.1, "C": 1},
    {"kernel": "rbf", "gamma": "scale", "C": 1},
    {"kernel": "rbf", "gamma": "scale", "C": 100},
    {"kernel": "rbf", "gamma": 10, "C": 1},
    {"kernel": "sigmoid", "C": 1},
]
# kernel = kształt granicy między klasami:
#   linear  - prosta linia (płaszczyzna)
#   poly    - krzywa wielomianu; degree = stopień (2 = parabola, 3 = bardziej wygięta)
#   rbf     - dowolnie wygięta granica; gamma = jak mocno się wygina
#   sigmoid - granica w kształcie funkcji sigmoidalnej (zwykle najsłabsza)
# C = jak bardzo karzemy pomyłki na treningu:
#   małe C  = granica „luźna”, prostsza
#   duże C  = granica stara się trafić każdy punkt (ryzyko overfittingu)


def porownaj_kernele(X_train, X_test, y_train, y_test, nazwa):
    """
    Uczy SVM z różnymi kernelami i parametrami, wypisuje tabelkę wyników
    i zapisuje ją do pliku wyniki/<nazwa>_kernele.csv.

    Parameters:
        X_train, X_test (DataFrame): cechy do nauki i do testu
        y_train, y_test (Series): klasy do nauki i do testu
        nazwa (str): nazwa zbioru (do nazwy pliku)
    """
    print("\nSVM: kernel i parametry -> trafność (trening / test)")
    wiersze = []
    # tu zbieramy wyniki, żeby na końcu zapisać je jako tabelkę

    for ustawienia in USTAWIENIA_SVM:
        model = make_pipeline(StandardScaler(), SVC(**ustawienia))
        # **ustawienia rozpakowuje słownik, np. SVC(kernel="rbf", gamma=0.1, C=1)
        model.fit(X_train, y_train)
        trening = model.score(X_train, y_train)
        test = model.score(X_test, y_test)

        opis = ", ".join(f"{k}={v}" for k, v in ustawienia.items())
        # zamienia słownik na tekst, np. "kernel=rbf, gamma=0.1, C=1"
        print(f"   {opis:35} -> {trening:.2%} / {test:.2%}")
        wiersze.append({"ustawienia": opis, "trening": round(trening, 4), "test": round(test, 4)})

    os.makedirs(os.path.join(FOLDER, "wyniki"), exist_ok=True)
    pd.DataFrame(wiersze).to_csv(os.path.join(FOLDER, "wyniki", f"{nazwa}_kernele.csv"), index=False)
    print(f"   [tabela zapisana: wyniki/{nazwa}_kernele.csv]")


def narysuj_granice_kerneli(X, y, nazwy_klas, cecha_x, cecha_y, nazwa):
    """
    Rysuje, jak wygląda granica decyzyjna SVM dla 4 kerneli.
    Żeby dało się to narysować, model uczy się tylko na 2 cechach (płaski wykres).

    Parameters:
        X (DataFrame): cechy
        y (Series): klasy
        nazwy_klas (list): opisy klas
        cecha_x, cecha_y (str): dwie cechy użyte do rysunku
        nazwa (str): nazwa zbioru
    """
    dwie_cechy = StandardScaler().fit_transform(X[[cecha_x, cecha_y]])
    # bierzemy tylko 2 kolumny i od razu je skalujemy

    fig, osie = plt.subplots(2, 2, figsize=(10, 9))
    # 4 małe wykresy w układzie 2 x 2

    for os_wykresu, kernel in zip(osie.flat, ["linear", "poly", "rbf", "sigmoid"]):
        model = SVC(kernel=kernel, C=1).fit(dwie_cechy, y)

        # siatka punktów pokrywająca cały wykres; dla każdego punktu
        # model mówi, jaka to klasa -> tak powstaje kolorowe tło
        x_min, x_max = dwie_cechy[:, 0].min() - 0.5, dwie_cechy[:, 0].max() + 0.5
        y_min, y_max = dwie_cechy[:, 1].min() - 0.5, dwie_cechy[:, 1].max() + 0.5
        siatka_x, siatka_y = np.meshgrid(
            np.linspace(x_min, x_max, 200),
            np.linspace(y_min, y_max, 200))
        tlo = model.predict(np.c_[siatka_x.ravel(), siatka_y.ravel()])

        os_wykresu.contourf(siatka_x, siatka_y, tlo.reshape(siatka_x.shape), alpha=0.25, cmap="coolwarm")
        # contourf = kolorowe obszary: jeden kolor = jedna klasa
        os_wykresu.scatter(dwie_cechy[:, 0], dwie_cechy[:, 1], c=y, s=6, cmap="coolwarm")
        trafnosc = model.score(dwie_cechy, y)
        os_wykresu.set_title(f"kernel={kernel}  (trafność {trafnosc:.1%})")
        os_wykresu.set_xlabel(f"{cecha_x} (przeskalowane)")
        os_wykresu.set_ylabel(f"{cecha_y} (przeskalowane)")

    fig.suptitle(f"{nazwa}: granica decyzyjna SVM dla różnych kerneli "
                 f"(niebieski = {nazwy_klas[0]}, czerwony = {nazwy_klas[1]})")
    zapisz_wykres(f"{nazwa}_kernele.png")


# ---------------------------------------------------------------------------
# 6. PRZYKŁADOWE WYWOŁANIE KLASYFIKATORÓW
# ---------------------------------------------------------------------------

def sklasyfikuj_przyklady(drzewo, svm, przyklady, kolumny, nazwy_klas):
    """
    Pyta oba modele o klasę nowych, przykładowych obiektów i wypisuje odpowiedzi.

    Parameters:
        drzewo: nauczone drzewo decyzyjne
        svm: nauczony SVM
        przyklady (list): lista obiektów; każdy obiekt to lista liczb (cech)
        kolumny (list): nazwy cech w tej samej kolejności co liczby
        nazwy_klas (list): opisy klas
    """
    print("\nPrzykładowe dane wejściowe -> odpowiedź drzewa / odpowiedź SVM")
    tabela = pd.DataFrame(przyklady, columns=kolumny)
    # modele uczyły się na tabeli z nazwami kolumn, więc pytamy też tabelą

    for (_, wiersz), wynik_drzewa, wynik_svm in zip(tabela.iterrows(),
                                                    drzewo.predict(tabela),
                                                    svm.predict(tabela)):
        cechy = ", ".join(f"{k}={v}" for k, v in wiersz.items())
        print(f"   [{cechy}]")
        print(f"      drzewo: {nazwy_klas[wynik_drzewa]:10} SVM: {nazwy_klas[wynik_svm]}")


# ---------------------------------------------------------------------------
# PROGRAM GŁÓWNY
# ---------------------------------------------------------------------------

def przeprowadz(nazwa, X, y, nazwy_klas, cecha_x, cecha_y, przyklady):
    """
    Cały scenariusz dla jednego zbioru danych (kroki 2-6).

    Parameters:
        nazwa (str): nazwa zbioru
        X (DataFrame): cechy
        y (Series): klasy
        nazwy_klas (list): opisy klas
        cecha_x, cecha_y (str): dwie cechy do wykresów
        przyklady (list): przykładowe obiekty do sklasyfikowania
    """
    print("\n" + "=" * 70)
    print(f"ZBIÓR: {nazwa.upper()}")
    print("=" * 70)

    narysuj_dane(X, y, nazwy_klas, cecha_x, cecha_y, nazwa)
    drzewo, svm, X_train, X_test, y_train, y_test = naucz_i_ocen(X, y, nazwy_klas, nazwa)
    porownaj_drzewa(X_train, X_test, y_train, y_test)
    porownaj_kernele(X_train, X_test, y_train, y_test, nazwa)
    narysuj_granice_kerneli(X, y, nazwy_klas, cecha_x, cecha_y, nazwa)
    sklasyfikuj_przyklady(drzewo, svm, przyklady, list(X.columns), nazwy_klas)


def main():
    """Uruchamia cały scenariusz dla obu zbiorów danych."""
    X, y, klasy = wczytaj_banknote()
    przeprowadz("banknote", X, y, klasy, "variance", "skewness", przyklady=[
        [3.6, 8.7, -2.8, -0.4],
        # duża variance i skewness -> spodziewamy się banknotu prawdziwego
        [-2.5, -6.0, 6.5, 0.5],
        # ujemna variance i skewness -> spodziewamy się banknotu fałszywego
        [0.3, 1.0, 1.5, -0.5],
        # wartości „pośrodku” -> ciekawe, co powiedzą modele
    ])

    X, y, klasy = wczytaj_rice()
    przeprowadz("rice", X, y, klasy, "Major_Axis_Length", "Minor_Axis_Length", przyklady=[
        [15000, 520, 225, 86, 0.92, 15300, 0.58],
        # duże, długie ziarno -> spodziewamy się Cammeo
        [11000, 420, 175, 81, 0.88, 11300, 0.66],
        # mniejsze, krótsze ziarno -> spodziewamy się Osmancik
        [12800, 465, 196, 84, 0.90, 13100, 0.62],
        # ziarno „pośrodku” między odmianami
    ])

    print("\nGotowe! Wykresy są w folderze wykresy/, tabele w folderze wyniki/.")


if __name__ == "__main__":
    main()
    # ten warunek = uruchom main() tylko, gdy odpalamy ten plik bezpośrednio
