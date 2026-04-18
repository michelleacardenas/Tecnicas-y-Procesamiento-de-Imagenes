import cv2
import numpy as np
import os

# Ruta base
ruta = 'C:/Users/marip/OneDrive/Documentos/TMPI/2doParcial/Practica_8'

# Cargar nombres de personas desde las carpetas
data_path = os.path.join(ruta, 'data')
person_names = os.listdir(data_path)

# Cargar modelo entrenado
reconocedor = cv2.face.EigenFaceRecognizer_create()
reconocedor.read(os.path.join(ruta, 'modeloEigenFaces.xml'))

# Cargar clasificador de rostro
clasificador = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Iniciar cámara
video = cv2.VideoCapture(0)

while True:
    ret, frame = video.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    aux_frame = gray.copy()
    faces = clasificador.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        rostro = aux_frame[y:y+h, x:x+w]
        rostro = cv2.resize(rostro, (150, 150), interpolation=cv2.INTER_CUBIC)

        result = reconocedor.predict(rostro)

        if result[1] < 5700:
            nombre = person_names[result[0]]
            color = (0, 255, 0)
            texto = nombre
        else:
            nombre = 'Desconocido'
            color = (0, 0, 255)
            texto = nombre

        cv2.putText(frame, texto, (x, y - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

    cv2.imshow('Reconocimiento Facial', frame)

    # Salir con ESC
    k = cv2.waitKey(1)
    if k == 27:
        break

video.release()
cv2.destroyAllWindows()
