import cv2
import numpy as np

img = cv2.imread(r'C:\Users\marip\OneDrive\Documentos\TMPI\Practica6/monedas.jpg')
cv2.imshow('Original', img)

gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Aplicar filtro Gaussiano para suavizar la imagen
gauss = cv2.GaussianBlur(gris, (5,5), 0)
cv2.imshow('Suavizada', gauss)

canny = cv2.Canny(gauss, 50, 150)
cv2.imshow('Canny', canny)

contornos, _ = cv2.findContours(canny, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

print(f"Objetos detectados: {len(contornos)}")

cv2.drawContours(img, contornos, -1, (0, 0, 255), 2)
cv2.imshow('Contornos', img)

cv2.waitKey(0)
cv2.destroyAllWindows()
