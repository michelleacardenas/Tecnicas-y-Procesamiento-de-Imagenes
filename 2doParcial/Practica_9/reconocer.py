import cv2
import numpy as np
import os

def emotion_image(emotion):
    ruta = 'C:/Users/marip/OneDrive/Documentos/TMPI/2doParcial/Practica_9/emojis/'
    if emotion == 'feliz':
        return cv2.imread(ruta + 'feliz.png')
    elif emotion == 'serio':
        return cv2.imread(ruta + 'serio.png')
    elif emotion == 'triste':
        return cv2.imread(ruta + 'triste.png')
    else:
        return None


metodo = 'LBPHFaces'
#metodo = 'FisherFaces'
#metodo = 'EigenFaces'


reconocedor = cv2.face.LBPHFaceRecognizer_create()
ruta = 'C:/Users/marip/OneDrive/Documentos/TMPI/2doParcial/Practica_9'
reconocedor.read(ruta + '/modelo' + metodo + '.xml')


d = 'C:/Users/marip/OneDrive/Documentos/TMPI/2doParcial/Practica_9/librerias/haarcascade_frontalface_default 1.xml'
data_path = 'C:/Users/marip/OneDrive/Documentos/TMPI/2doParcial/Practica_9/data'
emotions = ['feliz', 'serio', 'triste']


clasificacion = cv2.CascadeClassifier(d)


video = cv2.VideoCapture(0)

while True:
    ret, frame = video.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    aux_frame = gray.copy()

    # Preparamos espacio para mostrar el emoji a la derecha
    n_frame = cv2.hconcat([frame, np.zeros((frame.shape[0], 300, 3), dtype=np.uint8)])

    faces = clasificacion.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
    print(f"Detectadas {len(faces)} caras")

    for (x, y, w, h) in faces:
        rostro = aux_frame[y:y+h, x:x+w]
        rostro = cv2.resize(rostro, (150, 150), interpolation=cv2.INTER_CUBIC)
        result = reconocedor.predict(rostro)

        if result[1] < 70:
            if result[0] < len(emotions):
                emotion = emotions[result[0]]
                image = emotion_image(emotion)
                print(f"Resultado: {result[0]} -> {emotion}")

                cv2.putText(n_frame, emotion, (x, y - 10), 2, 1.2, (0, 255, 255), 2, cv2.LINE_AA)
                cv2.rectangle(n_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

                # Mostrar emoji a la derecha
                if image is not None:
                    emoji = cv2.resize(image, (300, 300))
                    n_frame[0:300, frame.shape[1]:] = emoji
                else:
                    print("⚠ No se pudo cargar el emoji.")
            else:
                cv2.putText(n_frame, 'Desconocido', (x, y - 10), 2, 1.2, (0, 0, 255), 2, cv2.LINE_AA)
                cv2.rectangle(n_frame, (x, y), (x + w, y + h), (0, 0, 255), 2)
        else:
            cv2.putText(n_frame, 'Desconocido', (x, y - 10), 2, 1.2, (0, 0, 255), 2, cv2.LINE_AA)
            cv2.rectangle(n_frame, (x, y), (x + w, y + h), (0, 0, 255), 2)

    cv2.imshow('Reconocimiento de emociones', n_frame)

    k = cv2.waitKey(1)
    if k == 27:
        break

video.release()
cv2.destroyAllWindows()