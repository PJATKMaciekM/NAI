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

model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)
model.summary()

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

evaluation_train = model.evaluate(train_ds)
print(f'Test Accuracy : {evaluation_train[1] * 100:.2f}%')
evaluation_val = model.evaluate(val_ds)
print(f'Test Accuracy : {evaluation_val[1] * 100:.2f}%')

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

X_val = np.concatenate([x.numpy() for x, _ in val_ds], axis=0)

misclassified_idx = np.where(y_true != y_pred)[0]
correct_idx = np.where(y_true == y_pred)[0]

np.random.shuffle(misclassified_idx)
np.random.shuffle(correct_idx)
def plot_images(data_index, cmap="gray"):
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