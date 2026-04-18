import numpy as np
from tensorflow.keras.metrics import MeanSquaredError
import tensorflow as tf
import matplotlib.pyplot as plt

# Registra la métrica mse
tf.keras.metrics.MeanSquaredError.__name__ = 'mse'

# Carga el modelo
modelo = tf.keras.models.load_model("modelo_cnn_daltonismo.h5", custom_objects={"mse": MeanSquaredError})

# Carga datos de prueba (simulados y originales)
X_test = np.load("X_train.npy")[:14].astype('float32') / 255.0
Y_test = np.load("Y_train.npy")[:14].astype('float32') / 255.0

# Predice
predicciones = modelo.predict(X_test)

# Muestra resultados
for i in range(len(X_test)):
    plt.figure(figsize=(12, 5), dpi=150)  # Mejor resolución
    plt.suptitle(f"Ejemplo {i+1}", fontsize=16)
    
    plt.subplot(1, 3, 1)
    plt.title("Simulado (visión daltónica)", fontsize=12)
    plt.imshow(np.clip(X_test[i], 0, 1))
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.title("Original", fontsize=12)
    plt.imshow(np.clip(Y_test[i], 0, 1))
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.title("Predicción (corregida)", fontsize=12)

    # 🔥 Normalizar predicción para mejorar visualización
    pred = predicciones[i]
    pred = (pred - pred.min()) / (pred.max() - pred.min() + 1e-8)

    plt.imshow(np.clip(pred, 0, 1))
    plt.axis("off")

    plt.tight_layout()
    plt.show()
