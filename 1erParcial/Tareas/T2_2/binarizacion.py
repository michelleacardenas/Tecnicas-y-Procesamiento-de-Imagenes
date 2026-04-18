import cv2
import numpy as np

image = cv2.imread(r'C:\Users\marip\OneDrive\Documentos\TMPI\Tareas\T2_2\img.JPG')

#Binarización Básica
_, binary_image = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY)
cv2.imshow("Imagen binarizada", binary_image)

#Binarización con Inversión
_, binary_image_inv = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY_INV)
cv2.imshow("Binarizacion Invertida", binary_image_inv)

#Binarización con Escala de Grises
gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
_, binary_gray_image = cv2.threshold(gray_image, 127, 255, cv2.THRESH_BINARY)
cv2.imshow("Binarizacion en escala de grises", binary_gray_image)

#Binarización con Umbral Dinámico
binary_image = cv2.adaptiveThreshold(gray_image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
cv2.imshow("Binarizacion Adaptativa", binary_image)

#Binarización con Borde
edges = cv2.Canny(gray_image, 100, 200)
_, edges_threshold = cv2.threshold(edges, 127, 255, cv2.THRESH_BINARY)
cv2.imshow("Binarizacion con Borde", edges_threshold)

key = cv2.waitKey(0)
if key == ord('q'):
    cv2.destroyAllWindows()

cv2.waitKey(0)
cv2.destroyAllWindows()