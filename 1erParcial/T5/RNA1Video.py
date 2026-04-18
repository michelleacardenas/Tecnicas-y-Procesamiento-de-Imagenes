import numpy as np
import cv2
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report

digits = datasets.load_digits()

print("Características del dataset Digits:", digits.data.shape)
print("Etiquetas del dataset Digits:", digits.target_names)

X_train, X_test, y_train, y_test = train_test_split(digits.data, digits.target, test_size=0.3, random_state=42)

mlp = MLPClassifier(hidden_layer_sizes=(50,), max_iter=1000, activation='relu', solver='adam', random_state=42)
mlp.fit(X_train, y_train)

y_pred = mlp.predict(X_test)

print(classification_report(y_test, y_pred))

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (8, 8))
    
    # Normaliza los valores de píxeles para coincidir con el dataset
    normalized = resized / 16.0
    flattened = normalized.flatten().reshape(1, -1)
    
    # Predice el dígito mostrado en la cámara
    prediction = mlp.predict(flattened)[0]
    
    cv2.putText(frame, f'Predicción: {prediction}', (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow('Reconocimiento de Dígitos', frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()