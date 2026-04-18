import cv2
import numpy as np

video = cv2.VideoCapture(0)

yellow_bajo = np.array([15, 100, 100], np.uint8)
yellow_alto = np.array([45, 255, 255], np.uint8)

while True:
    ref, frame = video.read()
    if ref:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask_yellow = cv2.inRange(hsv, yellow_bajo, yellow_alto)
        mask_yellowbis = cv2.bitwise_and(frame, frame, mask=mask_yellow)

        cv2.imshow('yellow', mask_yellow)
        cv2.imshow('yellowBis', mask_yellowbis)
        cv2.imshow('original', frame)

    # Espera por la tecla 'q' para salir
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Liberar la cámara y cerrar ventanas después de salir del bucle
video.release()
cv2.destroyAllWindows()
