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