import cv2
import numpy as np
import matplotlib.pyplot as plt

imagen = cv2.imread(r'C:\Users\marip\OneDrive\Documentos\TMPI\Tareas\T2_1/img.JPG')
imagen_gray = cv2.imread(r'C:\Users\marip\OneDrive\Documentos\TMPI\Tareas\T2_1/img.JPG', cv2.IMREAD_GRAYSCALE)

# Histograma en escala de grises
histograma = cv2.calcHist([imagen_gray], [0], None, [256], [0, 256])
plt.figure()
plt.plot(histograma)
plt.title('Histograma en escala de grises')
plt.show()

# Histogramas por canal de color
plt.figure()
canales = ('b', 'g', 'r')
for i, canal in enumerate(canales):
    hist = cv2.calcHist([imagen], [i], None, [256], [0, 256])
    plt.plot(hist, label=canal)
plt.legend()
plt.title('Histogramas por canal de color')
plt.show()

# Ecualización de histograma en escala de grises
imagen_eq = cv2.equalizeHist(imagen_gray)
cv2.imshow('Imagen Ecualizada', imagen_eq)

# Ecualización de histograma en imágenes a color
imagen_ycrcb = cv2.cvtColor(imagen, cv2.COLOR_BGR2YCrCb)
imagen_ycrcb[:, :, 0] = cv2.equalizeHist(imagen_ycrcb[:, :, 0])
imagen_eq_color = cv2.cvtColor(imagen_ycrcb, cv2.COLOR_YCrCb2BGR)
cv2.imshow('Imagen Ecualizada Color', imagen_eq_color)

# Histograma Acumulativo
histograma_acumulativo = histograma.cumsum()
plt.figure()
plt.plot(histograma_acumulativo)
plt.title('Histograma Acumulativo')
plt.show()

# Comparación de histogramas
imagen2 = cv2.imread('imagen2.jpg', cv2.IMREAD_GRAYSCALE)
hist1 = cv2.calcHist([imagen_gray], [0], None, [256], [0, 256])
hist2 = cv2.calcHist([imagen2], [0], None, [256], [0, 256])
comparacion = cv2.compareHist(hist1, hist2, cv2.HISTCMP_CORREL)
print(f'Similitud entre histogramas: {comparacion}')

# Histograma Normalizado
hist_norm = histograma / histograma.sum()
plt.figure()
plt.plot(hist_norm)
plt.title('Histograma Normalizado')
plt.show()

# Histograma con Máscara
mascara = np.zeros(imagen_gray.shape[:2], dtype=np.uint8)
mascara[50:200, 50:200] = 255
hist_mascara = cv2.calcHist([imagen_gray], [0], mascara, [256], [0, 256])
plt.figure()
plt.plot(hist_mascara)
plt.title('Histograma con Máscara')
plt.show()

# Histogramas en espacio HSV
imagen_hsv = cv2.cvtColor(imagen, cv2.COLOR_BGR2HSV)
hist_h = cv2.calcHist([imagen_hsv], [0], None, [256], [0, 256])
hist_s = cv2.calcHist([imagen_hsv], [1], None, [256], [0, 256])
hist_v = cv2.calcHist([imagen_hsv], [2], None, [256], [0, 256])
plt.figure()
plt.plot(hist_h, label='Hue')
plt.plot(hist_s, label='Saturation')
plt.plot(hist_v, label='Value')
plt.legend()
plt.title('Histogramas en espacio HSV')
plt.show()

# Backprojection del Histograma
imagen_roi = imagen[50:200, 50:200]
hist_roi = cv2.calcHist([imagen_roi], [0], None, [256], [0, 256])
cv2.normalize(hist_roi, hist_roi, 0, 255, cv2.NORM_MINMAX)
backproj = cv2.calcBackProject([imagen], [0], hist_roi, [0, 256], scale=1)
cv2.imshow('Backprojection', backproj)

cv2.waitKey(0)
cv2.destroyAllWindows()
