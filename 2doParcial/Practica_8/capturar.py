import cv2
import numpy as np
import os
import imutils

pnombre = 'Maria'

data_path = 'C:/Users/marip/OneDrive/Documentos/TMPI/2doParcial/Practica_8/data'
data_individuo = os.path.join(data_path, pnombre)

if not os.path.exists(data_individuo):
    os.makedirs(data_individuo)

video = cv2.VideoCapture(0)

# Usa el haarcascade que ya viene con OpenCV
d = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'

clasificacion = cv2.CascadeClassifier(d)

# Verifica que el clasificador cargó bien
if clasificacion.empty():
    raise IOError('No se pudo cargar el clasificador Haarcascade.')

contador = 0

while True:
    ret, frame = video.read()
    if not ret:
        break
    frame = imutils.resize(frame, width=640)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    aux_frame = frame.copy()
    faces = clasificacion.detectMultiScale(gray, 1.5, 5)
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        rostro = aux_frame[y:y + h, x:x + w]
        rostro = cv2.resize(rostro, (150, 150), interpolation=cv2.INTER_CUBIC)
        cv2.imwrite(os.path.join(data_individuo, f'rostro_{contador}.jpg'), rostro)
        contador += 1

    cv2.imshow('Frame', frame)
    k = cv2.waitKey(1)
    if k == 27 or contador >= 300:
        break

video.release()
cv2.destroyAllWindows()