r"""
Klasyfikacja - sieć neuronowa (TensorFlow / Keras).

Opis problemu:
    Uczymy wielowarstwową sieć neuronową (MLP) rozpoznawać zdjęcia z 7 klas (angry, disgust, fear, happy, sad, surprise, neutral)
    na podstawie zbioru FER-2013. Dane są dzielone na zbiór treningowy i testowy (28k/3.5k) oraz standaryzowane przed podaniem do sieci 
    (warstwy konwolucyjne: 64, 128, 256, 512 filtrów z aktywacją ReLU; warstwa wyjściowa: 7 neuronów z aktywacją softmax).
    
    Źródło danych: https://www.kaggle.com/datasets/msambare/fer2013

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
    # requirements.txt = lista bibliotek: pandas, numpy, matplotlib, scikit-learn, tensorflow, scipy, ipykernel

Uruchomienie:
    python z2_cifar.py
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
%matplotlib inline
import os

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input, Rescaling, RandomFlip, RandomRotation, RandomTranslation,
    Conv2D, BatchNormalization, MaxPool2D, Dropout, GlobalAveragePooling2D, Dense
)
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

"""
Sekcja 1: Wczytanie zbiorów danych z katalogów i optymalizacja potoku `tf.data`.
- `train_dir`, `test_dir`: ścieżki do folderów treningowego i testowego zbioru FER-2013
  na platformie Kaggle (każda klasa powinna znajdować się w osobnym podkatalogu).
- `IMG_SIZE = (48, 48)`, `BATCH_SIZE = 64`: docelowy rozmiar obrazów i wielkość paczki (batcha).
- `image_dataset_from_directory(...)`: tworzy obiekty `tf.data.Dataset` wczytujące obrazy
  w skali szarości (`color_mode='grayscale'`, 1 kanał) z etykietami w formacie one-hot
  (`label_mode='categorical'`).
  * Dla `train_ds` włączone jest tasowanie (`shuffle=True`).
  * Dla `val_ds` (wczytywanego z `test_dir`) tasowanie jest wyłączone (`shuffle=False`),
    co gwarantuje zgodność kolejności obrazów, etykiet rzeczywistych (`y_true`) i predykcji (`y_pred`).
- Optymalizacja wydajności (`tf.data`):
  * `.cache()`: przechowuje wczytane paczki danych w pamięci po pierwszej epoce, skracając
    czas kolejnych epok.
  * `.shuffle(1000)` na `train_ds`: tasuje kolejność paczek (ponieważ `image_dataset_from_directory`
    zwraca już pogrupowane batche) w buforze o rozmiarze 1000 elementów.
  * `.prefetch(buffer_size=AUTOTUNE)`: przygotowuje kolejną paczkę danych w tle równolegle
    z obliczeniami modelu, zmniejszając opóźnienia wejścia/wyjścia.
"""
train_dir = "/kaggle/input/datasets/msambare/fer2013/train/"
test_dir = "/kaggle/input/datasets/msambare/fer2013/test/"

IMG_SIZE = (48, 48)
BATCH_SIZE = 64

train_ds = tf.keras.utils.image_dataset_from_directory(
    train_dir,
    color_mode='grayscale',
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='categorical',
    shuffle=True
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    test_dir,
    color_mode='grayscale',
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='categorical',
    shuffle=False
)

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

"""
Sekcja 2: Definicja architektury konwolucyjnej sieci neuronowej (CNN).
- Wejście i normalizacja:
  * `Input(shape=(48, 48, 1))`: kształt pojedynczego obrazu twarzy w skali szarości.
  * `Rescaling(1./255)`: normalizuje wartości pikseli z zakresu [0, 255] do [0.0, 1.0]
    wewnątrz samego modelu (dane w `train_ds` i `val_ds` pozostają w skali 0–255).
- Łagodna augmentacja danych (aktywna automatycznie wyłącznie podczas treningu):
  * `RandomFlip("horizontal")`: losowe odbicie poziome.
  * `RandomRotation(0.05)`: losowy obrót do ±5% pełnego kąta (ok. ±18°).
  * `RandomTranslation(0.05, 0.05)`: losowe przesunięcie w pionie i poziomie do ±5% rozmiaru obrazu,
    ograniczające ryzyko obcięcia kluczowych rysów twarzy (oczu, ust).
- Cztery bloki konwolucyjne o podwajanej liczbie filtrów (64 -> 128 -> 256 -> 512):
  każdy blok składa się z dwóch warstw `Conv2D` (jądro 3x3, `padding='same'`, aktywacja `relu`),
  warstw `BatchNormalization` stabilizujących rozkład aktywacji, `MaxPool2D((2, 2))` zmniejszającego
  rozdzielczość przestrzenną dwukrotnie (kolejno: 48x48 -> 24x24 -> 12x12 -> 6x6 -> 3x3)
  oraz `Dropout(0.25)` ograniczającego przeuczenie.
- Lekka głowa klasyfikacyjna (Classification Head):
  * `GlobalAveragePooling2D()`: uśrednia każdą mapę cech 3x3 do pojedynczej wartości,
    tworząc wektor o długości 512 (znacznie mniej parametrów niż po użyciu `Flatten`).
  * `Dense(256, activation='relu')` + `BatchNormalization()` + `Dropout(0.5)`:
    warstwa w pełni połączona z silną regularyzacją.
  * `Dense(7, activation='softmax')`: zwraca rozkład prawdopodobieństwa dla 7 klas emocji.
"""
model = Sequential([
    Input(shape=(48, 48, 1)),
    Rescaling(1./255),

    # Mild GPU augmentation (doesn't crop out eyes/mouth)
    RandomFlip("horizontal"),
    RandomRotation(0.05),
    RandomTranslation(0.05, 0.05),

    # Block 1
    Conv2D(64, (3, 3), padding='same', activation='relu'),
    BatchNormalization(),
    Conv2D(64, (3, 3), padding='same', activation='relu'),
    BatchNormalization(),
    MaxPool2D((2, 2)),
    Dropout(0.25),

    # Block 2
    Conv2D(128, (3, 3), padding='same', activation='relu'),
    BatchNormalization(),
    Conv2D(128, (3, 3), padding='same', activation='relu'),
    BatchNormalization(),
    MaxPool2D((2, 2)),
    Dropout(0.25),

    # Block 3
    Conv2D(256, (3, 3), padding='same', activation='relu'),
    BatchNormalization(),
    Conv2D(256, (3, 3), padding='same', activation='relu'),
    BatchNormalization(),
    MaxPool2D((2, 2)),
    Dropout(0.25),

    # Block 4
    Conv2D(512, (3, 3), padding='same', activation='relu'),
    BatchNormalization(),
    Conv2D(512, (3, 3), padding='same', activation='relu'),
    BatchNormalization(),
    MaxPool2D((2, 2)),
    Dropout(0.25),

    # Lightweight classification head
    GlobalAveragePooling2D(),
    Dense(256, activation='relu'),
    BatchNormalization(),
    Dropout(0.5),
    Dense(7, activation='softmax')
])

"""
Sekcja 3: Kompilacja modelu i wyświetlenie podsumowania architektury.
- `optimizer=Adam(learning_rate=0.001)`: adaptacyjny optymalizator Adam z początkową
  szybkością uczenia równą 0.001.
- `loss='categorical_crossentropy'`: funkcja straty dla klasyfikacji wieloklasowej
  z etykietami w formacie one-hot.
- `metrics=['accuracy']`: monitorowanie dokładności klasyfikacji.
- `model.summary()`: wypisuje strukturę warstw, kształty tensorów wyjściowych
  oraz liczbę trenowalnych i nietrenowalnych parametrów.
"""
model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)
model.summary()

"""
Sekcja 4: Konfiguracja callbacków i trenowanie modelu.
- `earlystop` (`EarlyStopping`): monitoruje stratę walidacyjną (`val_loss`); zatrzymuje trening,
  gdy przez 10 kolejnych epok (`patience=10`) nie nastąpi poprawa, oraz przywraca wagi z epoki
  o najniższej wartości `val_loss` (`restore_best_weights=True`).
- `reduce_lr` (`ReduceLROnPlateau`): gdy `val_loss` nie poprawia się przez 4 epoki (`patience=4`),
  zmniejsza szybkość uczenia o połowę (`factor=0.5`), nie schodząc poniżej `min_lr=1e-6`.
- `model.fit(...)`: uruchamia trening na zbiorze `train_ds` z walidacją na `val_ds`
  przez maksymalnie 60 epok; historia metryk zapisywana jest w zmiennej `r`.
"""
earlystop = EarlyStopping(
    monitor='val_loss',
    patience=10,
    verbose=1,
    restore_best_weights=True
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=4,
    min_lr=1e-6,
    verbose=1
)

r = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=60,
    callbacks=[earlystop, reduce_lr]
)

"""
Sekcja 5: Wizualizacja krzywych uczenia (strata oraz dokładność).
- Tworzy figurę o rozmiarze 14x5 z dwoma wykresami obok siebie (układ 1x2):
  * prawy panel (`subplot(1, 2, 2)`): przebieg dokładności treningowej (`accuracy`)
    oraz walidacyjnej (`val_accuracy`),
  * lewy panel (`subplot(1, 2, 1)`): przebieg funkcji straty treningowej (`loss`)
    oraz walidacyjnej (`val_loss`).
- W legendzie etykieta `'test'` odnosi się do metryk walidacyjnych pochodzących z `val_ds`
  (czyli danych wczytanych z katalogu `test_dir`).
"""
plt.figure(figsize=(14,5))
plt.subplot(1,2,2)
plt.plot(r.history['accuracy'])
plt.plot(r.history['val_accuracy'])
plt.title('Model Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend(['train', 'test'], loc='upper left')

plt.subplot(1,2,1)
plt.plot(r.history['loss'])
plt.plot(r.history['val_loss'])
plt.title('model Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend(['train', 'test'], loc='upper left')
plt.show()

"""
Sekcja 6: Końcowa ewaluacja modelu na zbiorze treningowym oraz walidacyjnym/testowym.
- `model.evaluate(...)` zwraca parę `[loss, accuracy]`, a indeks `[1]` odpowiada dokładności
  wyświetlanej w procentach.
- Uwaga: oba komunikaty `print` używają tej samej etykiety `'Test Accuracy :'`, choć pierwszy
  wynik dotyczy zbioru treningowego (`evaluation_train` dla `train_ds`), a drugi zbioru
  walidacyjnego/testowego (`evaluation_val` dla `val_ds`).
"""
evaluation_train = model.evaluate(train_ds)
print(f'Test Accuracy : {evaluation_train[1] * 100:.2f}%')
evaluation_val = model.evaluate(val_ds)
print(f'Test Accuracy : {evaluation_val[1] * 100:.2f}%')

"""
Sekcja 7: Predykcja, macierz pomyłek oraz raport klasyfikacji.
- `class_names = sorted(os.listdir(test_dir))`: odczytuje nazwy klas w porządku alfabetycznym,
  co odpowiada kolejności etykiet stosowanej przez `image_dataset_from_directory` (przy założeniu,
  że w `test_dir` znajdują się wyłącznie podkatalogi klas).
- `y_true`: łączy etykiety rzeczywiste z kolejnych paczek `val_ds` i zamienia wektory one-hot
  na indeksy klas (0–6) za pomocą `np.argmax`.
- `y_pred_probs` i `y_pred`: wyliczają rozkłady prawdopodobieństw oraz indeksy przewidywanych klas
  dla `val_ds` (poprawność dopasowania do `y_true` wynika z `shuffle=False` w `val_ds`).
- `confusion_matrix` i `ConfusionMatrixDisplay`: obliczają i rysują macierz pomyłek
  w palecie kolorów `'Blues'` z pionowymi etykietami na osi X.
- `classification_report`: wypisuje precyzję, czułość, F1-score oraz wsparcie (support)
  dla każdej z 7 klas emocji i wartości uśrednione.
"""
class_names = sorted(os.listdir(test_dir))
y_true = np.concatenate([np.argmax(y.numpy(), axis=1) for _, y in val_ds])
y_pred_probs = model.predict(val_ds)
y_pred = np.argmax(y_pred_probs, axis=1)

cm = confusion_matrix(y_true, y_pred)
fig, ax = plt.subplots(figsize=(8, 8))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
disp.plot(xticks_rotation='vertical', ax=ax, cmap='Blues')
plt.title("FER-2013 Confusion Matrix")
plt.show()

print(classification_report(y_true, y_pred, target_names=class_names))

"""
Sekcja 8: Zbiór indeksów i wizualizacja losowych poprawnych oraz błędnych predykcji.
- `X_val`: łączy wszystkie obrazy z paczek `val_ds` w jedną tablicę NumPy o kształcie `(N, 48, 48, 1)`
  (wartości pikseli pozostają w oryginalnej skali 0–255, ponieważ skalowanie odbywa się w modelu).
- `misclassified_idx`, `correct_idx`: indeksy odpowiednio błędnie i poprawnie sklasyfikowanych próbek.
- `np.random.shuffle(...)`: losowo miesza obie tablice indeksów, dzięki czemu siatka 4x4 prezentuje
  różnorodne klasy zamiast 16 pierwszych obrazów z pierwszej alfabetycznie klasy.
- Na końcu funkcja `plot_images` wyświetla po 16 losowych przykładów poprawnych i błędnych predykcji.
"""
X_val = np.concatenate([x.numpy() for x, _ in val_ds], axis=0)

misclassified_idx = np.where(y_true != y_pred)[0]
correct_idx = np.where(y_true == y_pred)[0]

np.random.shuffle(misclassified_idx)
np.random.shuffle(correct_idx)
def plot_images(data_index, cmap="gray"):
    """
    Wyświetla siatkę 4x4 wybranych obrazów ze zbioru walidacyjnego z etykietą prawdziwą
    i przewidywaną przez model.

    Z przekazanej tablicy indeksów wybieranych jest maksymalnie 16 pierwszych elementów.
    Metoda `.squeeze()` usuwa wymiar kanału (przekształca `(48, 48, 1)` na `(48, 48)`),
    czego wymaga `matplotlib.axes.Axes.imshow` dla obrazów w skali szarości.

    Args:
        data_index (np.ndarray): Tablica indeksów próbek odnosząca się do globalnych tablic
            `X_val`, `y_true` oraz `y_pred`.
        cmap (str, optional): Nazwa mapy kolorów matplotlib. Domyślnie `"gray"`.
    """
    fig, ax = plt.subplots(4, 4, figsize=(12, 12))

    for i, indx in enumerate(data_index[:16]):
        # .squeeze() turns (48, 48, 1) into (48, 48) for imshow
        ax[i // 4, i % 4].imshow(X_val[indx].squeeze(), cmap=cmap)
        ax[i // 4, i % 4].axis('off')
        ax[i // 4, i % 4].set_title(
            f"True: {class_names[y_true[indx]]}\nPred: {class_names[y_pred[indx]]}",
            fontsize=10
        )

    plt.tight_layout()
    plt.show()

print("Correctly predicted images:")
plot_images(correct_idx)
print("Incorrectly predicted images:")
plot_images(misclassified_idx)