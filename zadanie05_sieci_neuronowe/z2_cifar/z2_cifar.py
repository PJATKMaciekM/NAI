r"""
Klasyfikacja - sieć neuronowa (TensorFlow / Keras).

Opis problemu:
    Uczymy wielowarstwową sieć neuronową (MLP) rozpoznawać zdjęcia z 10 klas (samolot, samochód, ptak, kot, jeleń, pies, żaba, koń, statek, ciężarówka) 
    na podstawie zbioru CIFAR-10. Dane są dzielone na zbiór treningowy i testowy (50k/10k) oraz standaryzowane przed podaniem do sieci (warstwy konwolucyjne: 32, 64, 128 filtrów z aktywacją ReLU; 
    warstwa wyjściowa: 10 neuronów z aktywacją softmax).
    
    Źródło danych: https://www.cs.toronto.edu/~kriz/cifar.html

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
    python z2_cifar.py
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.datasets import cifar10
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Conv2D, BatchNormalization, MaxPool2D, Dropout, Flatten, Dense, RandomFlip, RandomTranslation
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.metrics import classification_report, confusion_matrix

"""
Sekcja 2: Wczytanie i wstępne przetwarzanie danych CIFAR-10.
- `cifar10.load_data()`: pobiera lub wczytuje zbiór obrazów i dzieli go na zbiór
  treningowy (`X_train`, `y_train`) oraz testowy (`X_test`, `y_test`).
- Normalizacja pikseli: rzutowanie na typ `float32` i dzielenie przez `255.0`
  przeskalowuje wartości jasności kanałów z przedziału [0, 255] do [0.0, 1.0],
  co ułatwia i stabilizuje proces uczenia sieci.
- `to_categorical(..., 10)`: przekształca etykiety klas (0–9) na wektory binarne
  o długości 10 (one-hot encoding), wymagane przez funkcję straty `categorical_crossentropy`.
- Wyświetlenie kształtów (dimensions) wszystkich tablic pozwala szybko zweryfikować
  liczbę próbek, rozdzielczość obrazów i format etykiet.
"""
(X_train, y_train), (X_test, y_test) = cifar10.load_data()
X_train = X_train.astype('float32') / 255.0
X_test = X_test.astype('float32') / 255.0
y_train = to_categorical(y_train, 10)
y_test = to_categorical(y_test, 10)
print(f"X_train shape: {X_train.shape}")
print(f"y_train shape: {y_train.shape}")
print(f"X_test shape: {X_test.shape}")
print(f"y_test shape: {y_test.shape}")

"""
Sekcja 3: Nazwy klas i wizualizacja przykładowych obrazów.
- `class_names`: czytelne etykiety tekstowe odpowiadające indeksom 10 klas CIFAR-10
  (zdefiniowano również pomocniczą listę `labels` pisaną małymi literami, która nie jest
  wykorzystywana na wykresach).
- Pętla rysuje siatkę 4x4 zawierającą 16 pierwszych obrazów ze zbioru treningowego
  (`X_train`), ukrywając osie i siatkę pomocniczą.
- `class_names[np.argmax(y_train[i])]`: odczytuje indeks największej wartości (1)
  z wektora one-hot i przypisuje odpowiednią nazwę klasy jako podpis pod obrazem.
"""
class_names = ['Airplane','Automobile','Bird','Cat','Deer','Dog','Frog','Horse','Ship','Truck']
labels = ['airplane', 'automobile', 'bird', 'cat', 'deer', 
          'dog', 'frog', 'horse', 'ship', 'truck']
plt.figure(figsize=(10,10))
for i in range(16):
    plt.subplot(4,4,i+1)
    plt.xticks([])
    plt.yticks([])
    plt.grid(False)
    plt.imshow(X_train[i])
    plt.xlabel(class_names[np.argmax(y_train[i])])
plt.show()

"""
Sekcja 4: Definicja architektury konwolucyjnej sieci neuronowej (CNN).
- `INPUT_SHAPE = (32, 32, 3)`: wymiar wejściowy obrazów (32x32 piksele, 3 kanały RGB).
- `KERNEL_SIZE = (3, 3)`: rozmiar filtra (jądra splotu) w warstwach konwolucyjnych.
- Augmentacja danych (`RandomFlip`, `RandomTranslation`): losowe odbicia w poziomie
  i przesunięcia do 10% wysokości/szerokości, zwiększające różnorodność danych treningowych.
  Warstwy te są aktywne wyłącznie podczas treningu i wyłączane podczas walidacji oraz testu.
- Trzy bloki konwolucyjne o rosnącej liczbie filtrów (32 -> 64 -> 128):
  każdy blok zawiera dwie warstwy `Conv2D` (aktywacja `relu`, `padding='same'` zachowujący
  rozmiar przestrzenny map cech), warstwy `BatchNormalization` stabilizujące rozkład aktywacji
  i przyspieszające uczenie, `MaxPool2D((2, 2))` zmniejszający wymiary przestrzenne dwukrotnie
  oraz `Dropout(0.25)` losowo wyłączający 25% neuronów w celu ograniczenia przeuczenia.
- Część klasyfikacyjna (Classification Head):
  * `Flatten()`: spłaszcza trójwymiarowe mapy cech do jednowymiarowego wektora.
  * `Dense(128, activation='relu')`: warstwa w pełni połączona ucząca się nieliniowych zależności.
  * `Dropout(0.25)`: dodatkowa regularyzacja przed warstwą wyjściową.
  * `Dense(10, activation='softmax')`: zwraca rozkład prawdopodobieństwa dla 10 klas
    (wartości sumują się do 1).
"""
INPUT_SHAPE = (32, 32, 3)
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
Sekcja 5: Konfiguracja metryk, kompilacja modelu i podsumowanie architektury.
- `METRICS`: monitorowane wskaźniki — dokładność (`accuracy`), precyzja (`precision`)
  oraz czułość (`recall`).
- `loss='categorical_crossentropy'`: funkcja straty przeznaczona dla klasyfikacji
  wieloklasowej z etykietami w formacie one-hot.
- `optimizer='adam'`: adaptacyjny algorytm optymalizacji gradientowej.
- `model.summary()`: wyświetla strukturę sieci, kształty wyjść poszczególnych warstw
  oraz liczbę trenowalnych i nietrenowalnych parametrów.
"""
METRICS = [
    'accuracy',
    tf.keras.metrics.Precision(name='precision'),
    tf.keras.metrics.Recall(name='recall')
]

model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=METRICS)
model.summary()

"""
Sekcja 6: Trenowanie modelu.
- `epochs=30`: liczba pełnych przejść przez zbiór treningowy.
- `batch_size=64`: liczba obrazów przetwarzanych jednocześnie przed pojedynczą
  aktualizacją wag sieci.
- `validation_split=0.2`: wydzielenie 20% danych z `X_train` i `y_train` jako zbioru
  walidacyjnego do bieżącego śledzenia jakości generalizacji po każdej epoce.
- Wynik (`r`, obiekt `History`) przechowuje wartości straty i metryk dla kolejnych epok.
"""
r = model.fit(
    X_train, y_train,
    epochs=30,
    batch_size=64,
    validation_split=0.2
)

"""
Sekcja 7: Wizualizacja krzywych uczenia.
Na figurze o rozmiarze 12x16 (układ siatki 4x2, zapełnione pierwsze 4 pozycje)
wykreślane są przebiegi treningowe i walidacyjne zapisane w `r.history`:
1. Funkcja straty (`loss` oraz `val_loss`).
2. Dokładność (`accuracy` oraz `val_accuracy`).
3. Precyzja (`precision` oraz `val_precision`).
4. Czułość (`recall` oraz `val_recall`).
Porównanie par krzywych ułatwia wykrycie ewentualnego niedouczenia lub przeuczenia modelu.
"""
plt.figure(figsize=(12, 16))

plt.subplot(4, 2, 1)
plt.plot(r.history['loss'], label='Loss')
plt.plot(r.history['val_loss'], label='val_Loss')
plt.title('Loss Function Evolution')
plt.legend()

plt.subplot(4, 2, 2)
plt.plot(r.history['accuracy'], label='accuracy')
plt.plot(r.history['val_accuracy'], label='val_accuracy')
plt.title('Accuracy Function Evolution')
plt.legend()

plt.subplot(4, 2, 3)
plt.plot(r.history['precision'], label='precision')
plt.plot(r.history['val_precision'], label='val_precision')
plt.title('Precision Function Evolution')
plt.legend()

plt.subplot(4, 2, 4)
plt.plot(r.history['recall'], label='recall')
plt.plot(r.history['val_recall'], label='val_recall')
plt.title('Recall Function Evolution')
plt.legend()

"""
Sekcja 8: Ewaluacja modelu, predykcja, macierz pomyłek i raport klasyfikacji.
- `model.evaluate(X_test, y_test)`: oblicza stratę oraz metryki na zbiorze testowym;
  element `evaluation[1]` odpowiada dokładności (accuracy), wyświetlanej w procentach.
- `model.predict(X_test)` i `np.argmax(..., axis=1)`: wyznaczają rozkłady prawdopodobieństw
  oraz najbardziej prawdopodobne indeksy klas (`y_pred`, a następnie ponownie wyliczone
  `y_pred_probs` i `y_pred_classes`).
- `y_true = np.argmax(y_test, axis=1)`: konwertuje rzeczywiste etykiety one-hot
  z powrotem na indeksy klas (0–9).
- `confusion_matrix` i `ConfusionMatrixDisplay`: obliczają oraz rysują macierz pomyłek
  z etykietami klas i mapą kolorów `'summer'`.
- `classification_report`: wypisuje szczegółowe metryki dla każdej z 10 klas
  (precyzja, czułość, F1-score, wsparcie) oraz wartości uśrednione.
"""
evaluation = model.evaluate(X_test, y_test)
print(f'Test Accuracy : {evaluation[1] * 100:.2f}%')

y_pred = model.predict(X_test)
y_pred = np.argmax(y_pred, axis=1)

y_true = np.argmax(y_test, axis=1)

y_pred_probs = model.predict(X_test)
y_pred_classes = np.argmax(y_pred_probs, axis=1)

cm = confusion_matrix(y_true, y_pred_classes)

fig, ax = plt.subplots(figsize=(10, 10))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
disp.plot(xticks_rotation='vertical', ax=ax, cmap='summer')
plt.show()

print(classification_report(y_true, y_pred_classes, target_names=class_names))