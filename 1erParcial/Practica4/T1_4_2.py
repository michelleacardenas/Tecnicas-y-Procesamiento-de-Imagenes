import cv2
import numpy as np

imagen = cv2.imread("img.JPG")
cv2.imshow('Imagen Original', imagen)
cv2.waitKey(0)

yellow_bajo = np.array([15, 100, 100], np.uint8)
yellow_alto = np.array([45, 255, 255], np.uint8)

green_bajo = np.array([46, 100, 100], np.uint8)
green_alto = np.array([90, 255, 255], np.uint8)

blue_bajo = np.array([91, 100, 100], np.uint8)
blue_alto = np.array([130, 255, 255], np.uint8)

red_bajo1 = np.array([0, 100, 100], np.uint8)
red_alto1 = np.array([10, 255, 255], np.uint8)

red_bajo2 = np.array([175, 100, 100], np.uint8)
red_alto2 = np.array([180, 255, 255], np.uint8)

hsv = cv2.cvtColor(imagen, cv2.COLOR_BGR2HSV)

mask_yellow = cv2.inRange(hsv, yellow_bajo, yellow_alto)
mask_green = cv2.inRange(hsv, green_bajo, green_alto)
mask_blue = cv2.inRange(hsv, blue_bajo, blue_alto)
mask_red1 = cv2.inRange(hsv, red_bajo1, red_alto1)
mask_red2 = cv2.inRange(hsv, red_bajo2, red_alto2)

mask_red = cv2.bitwise_or(mask_red1, mask_red2)

mask_yellowBis = cv2.bitwise_and(imagen, imagen, mask=mask_yellow)
mask_greenBis = cv2.bitwise_and(imagen, imagen, mask=mask_green)
mask_blueBis = cv2.bitwise_and(imagen, imagen, mask=mask_blue)
mask_redBis = cv2.bitwise_and(imagen, imagen, mask=mask_red)

cv2.imshow('Amarillo', mask_yellowBis)
cv2.imshow('Verde', mask_greenBis)
cv2.imshow('Azul', mask_blueBis)
cv2.imshow('Rojo', mask_redBis)

cv2.imshow('Imagen Original', imagen)

cv2.waitKey(0)
cv2.destroyAllWindows()

#Michelle
