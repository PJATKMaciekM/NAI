r"""
Klasyfikacja - sieć neuronowa (TensorFlow / Keras).

Opis problemu:
    Uczymy wielowarstwową sieć neuronową (MLP) rozpoznawać, czy banknot jest
    prawdziwy (0), czy fałszywy (1) na podstawie 4 cech liczbowych policzonych
    ze zdjęcia banknotu. Dane są dzielone na zbiór treningowy i testowy (70/30)
    oraz standaryzowane przed podaniem do sieci (warstwy ukryte: 10, 20, 10
    neuronów z aktywacją ReLU; warstwa wyjściowa: 1 neuron z aktywacją sigmoid).

    Zbiór danych: Banknote Authentication (plik lokalny: banknote_authentication.csv)
    Źródło danych: https://raw.githubusercontent.com/jbrownlee/Datasets/master/banknote_authentication.csv

Autorzy:
- Paweł Kozłowski, Maciej Moroz

Źródła:
- https://www.tensorflow.org/guide/keras/sequential_model
- https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html
- https://scikit-learn.org/stable/modules/model_evaluation.html#classification-report

Przygotowanie środowiska:
0. Zainstaluj Pythona 3: https://www.python.org/downloads/
   Upewnij się, że plik banknote_authentication.csv znajduje się w tym samym folderze co skrypt.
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
    python z1_banknotes.py
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.layers import Dense, Input
df=pd.read_csv('banknote_authentication.csv')
X = df.drop('Class', axis=1)
y = df['Class']
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.30,random_state=42)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = Sequential([
    Input(shape=(X_train.shape[1],)),  # Fixes the 0-params summary issue
    Dense(10, activation='relu'),
    Dense(20, activation='relu'),
    Dense(10, activation='relu'),
    Dense(1, activation='sigmoid')
])
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)
model.summary()
model.fit(
    X_train,
    y_train,
    epochs=50,
    batch_size=20,
    shuffle=True
)
predictions = model.predict(X_test)
pred_classes = (predictions >= 0.5).astype(int)

print(confusion_matrix(y_test, pred_classes))
print(classification_report(y_test, pred_classes))