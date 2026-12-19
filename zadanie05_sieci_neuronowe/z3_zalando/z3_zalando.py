r"""
Klasyfikacja - sieć neuronowa (TensorFlow / Keras).

Opis problemu:
    Uczymy wielowarstwową sieć neuronową (MLP) rozpoznawać zdjęcia z 10 klas (T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle Boot)
    na podstawie zbioru Zalando Research Fashion MNIST. Dane są dzielone na zbiór treningowy i testowy (60k/10k) oraz standaryzowane przed podaniem do sieci (warstwy konwolucyjne: 32,
    64, 128 filtrów z aktywacją ReLU; warstwa wyjściowa: 10 neuronów z aktywacją softmax).
    
    Źródło danych: https://github.com/zalandoresearch/fashion-mnist

Autorzy:
- Paweł Kozłowski, Maciej Moroz

Źródła:
- https://www.tensorflow.org/guide/keras/sequential_model
- https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html
- https://scikit-learn.org/stable/modules/model_evaluation.html#classification-report

Przygotowanie środowiska:
0. Zainstaluj Pythona 3: https://www.python.org/downloads/
   Upewnij się, że plik cifar-10-batches-py znajduje się w tym samym folderze co skrypt.
    macOS / Linux:
        python3 -m venv .venv
        source .venv/bin/activate
        python -m pip install -r ../requirements.txt
    Windows:
        python -m venv .venv
        .venv\Scripts\activate
        python -m pip install -r ../requirements.txt
    # venv = osobne środowisko z bibliotekami dla projektu
    # requirements.txt = lista bibliotek: pandas, numpy, matplotlib, scikit-learn, tensorflow

Uruchomienie:
    python z3_zalando.py
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
%matplotlib inline

import tensorflow as tf
from tensorflow.keras.datasets import cifar10
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Conv2D, BatchNormalization, MaxPool2D, Dropout, Flatten, Dense, RandomFlip, RandomTranslation
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.metrics import classification_report, confusion_matrix

"""
Sekcja 1: Wczytanie danych z plików CSV, słownik klas oraz stałe konfiguracyjne.
- `train_data`, `test_data`: zbiory Fashion MNIST wczytane ze ścieżek Kaggle; pierwsza kolumna
  (`label`) zawiera etykietę klasy, a pozostałe kolumny odpowiadają wartościom pikseli obrazu.
- `labels`: mapowanie indeksów numerycznych (0–9) na angielskie nazwy kategorii odzieży i obuwia.
- Stałe konfiguracyjne:
  * `IMG_ROWS = 28`, `IMG_COLS = 28`: wymiary obrazu w pikselach.
  * `NUM_CLASSES = 10`: liczba klas w zbiorze danych.
  * `TEST_SIZE = 0.2`: odsetek (20%) zbioru `train_data` wydzielany jako zbiór walidacyjny.
  * `RANDOM_STATE = 42`: ziarno generatora liczb losowych zapewniające powtarzalność podziału.
"""
train_data = pd.read_csv("/kaggle/input/datasets/zalando-research/fashionmnist/fashion-mnist_train.csv")
test_data = pd.read_csv("/kaggle/input/datasets/zalando-research/fashionmnist/fashion-mnist_test.csv")
labels = {0 : "T-shirt/top", 1: "Trouser", 2: "Pullover", 3: "Dress", 4: "Coat",5: "Sandal", 6: "Shirt", 7: "Sneaker", 8: "Bag", 9: "Ankle Boot"}

IMG_ROWS = 28
IMG_COLS = 28
NUM_CLASSES = 10
TEST_SIZE = 0.2
RANDOM_STATE = 42
def sample_images_data(data):
    """
    Pobiera po 4 przykładowe obrazy z każdej klasy ze zbioru danych w formacie DataFrame.

    Dla każdego klucza w globalnym słowniku `labels` wybiera cztery pierwsze rekordy,
    przekształca wektor pikseli (od kolumny o indeksie 1) do macierzy 2D o wymiarach
    (`IMG_ROWS`, `IMG_COLS`) i zapisuje obrazy wraz z odpowiadającymi im etykietami.

    Args:
        data (pd.DataFrame): Zbiór danych zawierający kolumnę `'label'` jako pierwszą
            kolumnę oraz wartości pikseli w kolejnych kolumnach.

    Returns:
        tuple: Krotka `(sample_images, sample_labels)` zawierająca:
            - `sample_images` (list[np.ndarray]): Lista dwuwymiarowych obrazów (typ. 40 — po 4 na klasę).
            - `sample_labels` (list[int]): Lista odpowiadających im etykiet klas.
    """
    # An empty list to collect some samples
    sample_images = []
    sample_labels = []

    # Iterate over the keys of the labels dictionary defined in the above cell
    for k in labels.keys():
        # Get four samples for each category
        samples = data[data["label"] == k].head(4)
        # Append the samples to the samples list
        for j, s in enumerate(samples.values):
            # First column contain labels, hence index should start from 1
            img = np.array(samples.iloc[j, 1:]).reshape(IMG_ROWS,IMG_COLS)
            sample_images.append(img)
            sample_labels.append(samples.iloc[j, 0])

    print("Total number of sample images to plot: ", len(sample_images))
    return sample_images, sample_labels

train_sample_images, train_sample_labels = sample_images_data(train_data)

def plot_sample_images(data_sample_images,data_sample_labels,cmap="Blues"):
    """
    Wyświetla siatkę 5x8 przykładowych obrazów wraz z nazwami ich klas.

    Każdy obraz rysowany jest bez widocznych osi, a nad nim umieszczany jest tytuł
    odczytany ze słownika `labels`.

    Args:
        data_sample_images (list[np.ndarray]): Lista obrazów 2D do wyświetlenia (do 40 sztuk).
        data_sample_labels (list[int]): Lista odpowiadających im etykiet numerycznych.
        cmap (str, optional): Nazwa mapy kolorów matplotlib. Domyślnie `"Blues"`.
    """
    f, ax = plt.subplots(5,8, figsize=(16,10))

    for i, img in enumerate(data_sample_images):
        ax[i//8, i%8].imshow(img, cmap=cmap)
        ax[i//8, i%8].axis('off')
        ax[i//8, i%8].set_title(labels[data_sample_labels[i]])
    plt.show()    
    
plot_sample_images(train_sample_images,train_sample_labels, "Greys")

def data_preprocessing(raw):
    """
    Przetwarza surowe dane tabelaryczne do formatu wymaganego przez sieć CNN.

    Wykonuje kodowanie one-hot etykiet klas (`raw.label`), przekształca płaskie
    wiersze pikseli do tensora 4D `(liczba_obrazów, IMG_ROWS, IMG_COLS, 1)`
    oraz normalizuje wartości pikseli z zakresu [0, 255] do przedziału [0.0, 1.0].

    Args:
        raw (pd.DataFrame): Surowy zbiór danych zawierający kolumnę `'label'`
            oraz kolumny pikseli począwszy od indeksu 1.

    Returns:
        tuple: Krotka `(out_x, out_y)` zawierająca:
            - `out_x` (np.ndarray): Znormalizowane obrazy o kształcie `(N, 28, 28, 1)`.
            - `out_y` (np.ndarray): Etykiety zakodowane metodą one-hot o kształcie `(N, 10)`.
    """
    out_y = to_categorical(raw.label, NUM_CLASSES)
    num_images = raw.shape[0]
    x_as_array = raw.values[:,1:]
    x_shaped_array = x_as_array.reshape(num_images, IMG_ROWS, IMG_COLS, 1)
    out_x = x_shaped_array / 255
    return out_x, out_y

"""
Sekcja 2: Wstępne przetwarzanie zbiorów i podział na zbiór treningowy oraz walidacyjny.
- Wywołanie `data_preprocessing` dla `train_data` oraz `test_data`.
- `train_test_split`: wydziela 20% danych z `(X, y)` jako zbiór walidacyjny `(X_val, y_val)`
  przy użyciu stałego `RANDOM_STATE = 42`, pozostawiając 80% jako zbiór treningowy.
- Wypisanie liczby wierszy i kształtów obrazów dla wszystkich trzech zbiorów.
"""
X, y = data_preprocessing(train_data)
X_test, y_test = data_preprocessing(test_data)

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)
print("Fashion MNIST train -  rows:",X_train.shape[0]," columns:", X_train.shape[1:4])
print("Fashion MNIST valid -  rows:",X_val.shape[0]," columns:", X_val.shape[1:4])
print("Fashion MNIST test -  rows:",X_test.shape[0]," columns:", X_test.shape[1:4])

"""
Sekcja 3: Definicja architektury konwolucyjnej sieci neuronowej (CNN).
- `INPUT_SHAPE = (28, 28, 1)`: rozmiar pojedynczego obrazu w skali szarości (1 kanał).
- `KERNEL_SIZE = (3, 3)`: rozmiar filtra (jądra splotu) w warstwach `Conv2D`.
- Augmentacja danych (`RandomFlip`, `RandomTranslation`): losowe odbicia w poziomie
  i przesunięcia do 10% wysokości/szerokości, stosowane automatycznie tylko w fazie treningu.
- Trzy bloki konwolucyjne o rosnącej liczbie filtrów (32 -> 64 -> 128):
  każdy zawiera dwie warstwy `Conv2D` (aktywacja `relu`, `padding='same'`), normalizację
  wsadową `BatchNormalization` stabilizującą uczenie, `MaxPool2D((2, 2))` zmniejszający
  wymiary przestrzenne map cech dwukrotnie (z zaokrągleniem w dół przy nieparzystym rozmiarze)
  oraz `Dropout(0.25)` losowo zerujący 25% aktywacji w celu ograniczenia przeuczenia.
- Głowa klasyfikacyjna (Classification Head):
  * `Flatten()`: spłaszcza trójwymiarowe mapy cech do wektora 1D.
  * `Dense(128, activation='relu')`: warstwa gęsta ucząca się wysokopoziomowych zależności.
  * `Dropout(0.25)`: dodatkowa regularyzacja przed warstwą wyjściową.
  * `Dense(10, activation='softmax')`: zwraca rozkład prawdopodobieństwa dla 10 klas.
"""
INPUT_SHAPE = (28, 28, 1)
KERNEL_SIZE = (3, 3)

model = Sequential([
    # Explicit Input layer (modern Keras best practice)
    Input(shape=INPUT_SHAPE),

    # GPU-accelerated Data Augmentation (automatically inactive during validation/testing)
    RandomFlip("horizontal"),
    RandomTranslation(height_factor=0.1, width_factor=0.1),

    # Convolutional Block 1
    Conv2D(32, KERNEL_SIZE, activation='relu', padding='same'),
    BatchNormalization(),
    Conv2D(32, KERNEL_SIZE, activation='relu', padding='same'),
    BatchNormalization(),
    MaxPool2D(pool_size=(2, 2)),
    Dropout(0.25),

    # Convolutional Block 2
    Conv2D(64, KERNEL_SIZE, activation='relu', padding='same'),
    BatchNormalization(),
    Conv2D(64, KERNEL_SIZE, activation='relu', padding='same'),
    BatchNormalization(),
    MaxPool2D(pool_size=(2, 2)),
    Dropout(0.25),

    # Convolutional Block 3
    Conv2D(128, KERNEL_SIZE, activation='relu', padding='same'),
    BatchNormalization(),
    Conv2D(128, KERNEL_SIZE, activation='relu', padding='same'),
    BatchNormalization(),
    MaxPool2D(pool_size=(2, 2)),
    Dropout(0.25),

    # Classification Head
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.25),
    Dense(10, activation='softmax')
])

"""
Sekcja 4: Konfiguracja metryk, kompilacja modelu i podsumowanie architektury.
- `METRICS`: monitorowane wskaźniki — dokładność (`accuracy`), precyzja (`precision`)
  oraz czułość (`recall`).
- `loss='categorical_crossentropy'`: funkcja straty dla klasyfikacji wieloklasowej
  z etykietami w formacie one-hot.
- `optimizer='adam'`: adaptacyjny algorytm optymalizacji gradientowej.
- `model.summary()`: wyświetla warstwy sieci, kształty wyjściowe i liczbę parametrów.
"""
METRICS = [
    'accuracy',
    tf.keras.metrics.Precision(name='precision'),
    tf.keras.metrics.Recall(name='recall')
]

model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=METRICS)
model.summary()

"""
Sekcja 5: Trenowanie modelu.
- `batch_size=64`: liczba próbek przetwarzanych przed pojedynczą aktualizacją wag.
- `epochs=30`: liczba pełnych przejść przez zbiór treningowy.
- `validation_data=(X_val, y_val)`: jawnie przekazany zbiór walidacyjny służący
  do monitorowania straty i metryk po każdej epoce.
- Zwrócony obiekt `History` zapisywany jest w zmiennej `train_model`.
"""
train_model = model.fit(X_train, y_train,
                  batch_size=64,
                  epochs=30,
                  validation_data=(X_val, y_val))

"""
Sekcja 6: Wizualizacja krzywych uczenia.
Na figurze o rozmiarze 12x16 (układ siatki 4x2, zapełnione 4 pierwsze pozycje)
wykreślane są przebiegi treningowe oraz walidacyjne z obiektu `train_model.history`:
1. Funkcja straty (`loss` i `val_loss`).
2. Dokładność (`accuracy` i `val_accuracy`).
3. Precyzja (`precision` i `val_precision`).
4. Czułość (`recall` i `val_recall`).
Porównanie par krzywych pomaga ocenić zbieżność treningu oraz wykryć ewentualne
niedouczenie lub przeuczenie modelu.
"""
plt.figure(figsize=(12, 16))

plt.subplot(4, 2, 1)
plt.plot(train_model.history['loss'], label='Loss')
plt.plot(train_model.history['val_loss'], label='val_Loss')
plt.title('Loss Function Evolution')
plt.legend()

plt.subplot(4, 2, 2)
plt.plot(train_model.history['accuracy'], label='accuracy')
plt.plot(train_model.history['val_accuracy'], label='val_accuracy')
plt.title('Accuracy Function Evolution')
plt.legend()

plt.subplot(4, 2, 3)
plt.plot(train_model.history['precision'], label='precision')
plt.plot(train_model.history['val_precision'], label='val_precision')
plt.title('Precision Function Evolution')
plt.legend()

plt.subplot(4, 2, 4)
plt.plot(train_model.history['recall'], label='recall')
plt.plot(train_model.history['val_recall'], label='val_recall')
plt.title('Recall Function Evolution')
plt.legend()

"""
Sekcja 7: Ewaluacja modelu, predykcja, macierz pomyłek i raport klasyfikacji.
- `model.evaluate(X_test, y_test)`: wylicza stratę i metryki na zbiorze testowym;
  `evaluation[1]` odpowiada dokładności (accuracy), wypisywanej w procentach.
- `model.predict(X_test)` i `np.argmax(..., axis=1)`: wyznaczają rozkłady prawdopodobieństw
  oraz indeksy przewidywanych klas (uwaga: predykcja na `X_test` wywoływana jest w kodzie
  dwukrotnie — najpierw dla `y_pred`, następnie dla `y_pred_probs` i `y_pred_classes`).
- `y_true = np.argmax(y_test, axis=1)`: przekształca etykiety one-hot zbioru testowego
  z powrotem na indeksy klas (0–9).
- `confusion_matrix` i `ConfusionMatrixDisplay`: obliczają i rysują macierz pomyłek
  z etykietami klas i mapą kolorów `'summer'`.
- `classification_report`: wyświetla precyzję, czułość, F1-score i wsparcie (support)
  dla każdej z 10 klas oraz średnie zbiorcze.
"""
evaluation = model.evaluate(X_test, y_test)
print(f'Test Accuracy : {evaluation[1] * 100:.2f}%')

y_pred = model.predict(X_test)
y_pred = np.argmax(y_pred, axis=1)

y_true = np.argmax(y_test, axis=1)

# 2. Get predictions and convert probabilities to 1D class indices (0-9)
y_pred_probs = model.predict(X_test)
y_pred_classes = np.argmax(y_pred_probs, axis=1)

# 3. Compute and plot the confusion matrix
cm = confusion_matrix(y_true, y_pred_classes)

fig, ax = plt.subplots(figsize=(10, 10))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels.values())
disp.plot(xticks_rotation='vertical', ax=ax, cmap='summer')
plt.show()

# 4. Print classification report
print(classification_report(y_true, y_pred_classes, target_names=labels.values()))

"""
Sekcja 8: Zliczenie i wizualizacja poprawnych oraz błędnych predykcji.
- Wybiera maksymalnie pierwszych 10 000 predykcji (`p`) i etykiet rzeczywistych (`y`).
- `np.nonzero(p==y)[0]` i `np.nonzero(p!=y)[0]`: zwracają indeksy odpowiednio poprawnie
  oraz błędnie sklasyfikowanych próbek w zbiorze testowym i wypisują ich liczności.
- Następnie funkcja `plot_images` wizualizuje do 16 pierwszych poprawnych przykładów
  w odcieniach zieleni (`"Greens"`) oraz do 16 pierwszych błędnych przykładów w odcieniach
  czerwieni (`"Reds"`).
"""
p = y_pred_classes[:10000]
y = y_true[:10000]
correct = np.nonzero(p==y)[0]
incorrect = np.nonzero(p!=y)[0]
print("Correct predicted classes:",correct.shape[0])
print("Incorrect predicted classes:",incorrect.shape[0])

def plot_images(data_index,cmap="Blues"):
    """
    Wyświetla siatkę 4x4 wybranych obrazów ze zbioru testowego wraz z etykietą prawdziwą
    i przewidywaną przez model.

    Z przekazanej listy indeksów pobieranych jest maksymalnie 16 pierwszych pozycji.
    Tytuł każdego obrazu ma postać `"True:<klasa_rzeczywista>  Pred:<klasa_przewidziana>"`.

    Args:
        data_index (np.ndarray): Tablica indeksów próbek w globalnych tablicach `X_test`,
            `y_true` oraz `y_pred_classes`.
        cmap (str, optional): Nazwa mapy kolorów matplotlib. Domyślnie `"Blues"`.
    """
    # Plot the sample images now
    f, ax = plt.subplots(4,4, figsize=(15,15))

    for i, indx in enumerate(data_index[:16]):
        ax[i//4, i%4].imshow(X_test[indx].reshape(IMG_ROWS,IMG_COLS), cmap=cmap)
        ax[i//4, i%4].axis('off')
        ax[i//4, i%4].set_title("True:{}  Pred:{}".format(labels[y_true[indx]],labels[y_pred_classes[indx]]))
    plt.show()    
    
plot_images(correct, "Greens")
plot_images(incorrect, "Reds")