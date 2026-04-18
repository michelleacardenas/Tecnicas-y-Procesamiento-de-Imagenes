import cv2
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

def extraer_caracteristicas(imagen):
    imagen = cv2.resize(imagen, (100, 100))
    
    hsv = cv2.cvtColor(imagen, cv2.COLOR_BGR2HSV)
    
    promedio_hsv = np.mean(hsv, axis=(0, 1))
    
    return promedio_hsv

caracteristicas = np.array([
    [10, 200, 150],  # Características para "Rosa"
    [80, 150, 180],  # Características para "Margarita"
    [130, 80, 150],  # Características para "Lirio"
    [40, 255, 200]   # Características para "Girasol"
])

etiquetas = np.array([1, 0, 2, 3])  # 0 = Rosa, 1 = Margarita, 2 = Lirio, 3 = Girasol

scaler = StandardScaler()
caracteristicas_escaladas = scaler.fit_transform(caracteristicas)

knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(caracteristicas_escaladas, etiquetas)

imagen_nueva = cv2.imread(r'C:\Users\marip\OneDrive\Documentos\TMPI\T5\rosas.jpg')

if imagen_nueva is None:
    print("Error: No se pudo cargar la imagen.")
    exit()

caracteristicas_nueva = extraer_caracteristicas(imagen_nueva)
caracteristicas_nueva_escalada = scaler.transform([caracteristicas_nueva])

prediccion = knn.predict(caracteristicas_nueva_escalada)

nombres_flor = ["Rosa", "Margarita", "Lirio", "Girasol"]
print(f"La flor en la imagen es un/a {nombres_flor[prediccion[0]]}")

cv2.imshow("Flor a clasificar", imagen_nueva)
cv2.waitKey(0)
cv2.destroyAllWindows()