import os
import numpy as np
from PIL import Image
from utils.simulacion_daltonismo import simular_deuteranopia

def cargar_imagenes(directorio, tamaño=(256, 256)):
    imagenes = []
    for archivo in os.listdir(directorio):
        if archivo.lower().endswith(('.jpg', '.png', '.jpeg')):
            ruta = os.path.join(directorio, archivo)
            img = Image.open(ruta).resize(tamaño).convert('RGB')
            imagenes.append(np.array(img))
    return np.array(imagenes)

# Ruta a imágenes normales
imagenes_normales = cargar_imagenes("imagenes")

# Genera simuladas
imagenes_simuladas = np.array([simular_deuteranopia(img) for img in imagenes_normales])

# Guardar para usar en el entrenamiento
np.save("X_train.npy", imagenes_simuladas)
np.save("Y_train.npy", imagenes_normales)