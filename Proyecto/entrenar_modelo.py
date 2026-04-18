import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

# Cargar datos
X_train = np.load("X_train.npy").astype('float32') / 255.0
Y_train = np.load("Y_train.npy").astype('float32') / 255.0

# Definir modelo
modelo = models.Sequential([
    layers.Input(shape=(256, 256, 3)),
    layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
    layers.MaxPooling2D(),
    layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
    layers.UpSampling2D(),
    layers.Conv2D(3, (3, 3), activation='sigmoid', padding='same'),
])

modelo.compile(optimizer='adam', loss='mse')
modelo.summary()

# Entrenar
modelo.fit(X_train, Y_train, epochs=14, batch_size=8, validation_split=0.1)

# Guardar
modelo.save("modelo_cnn_daltonismo.h5")
