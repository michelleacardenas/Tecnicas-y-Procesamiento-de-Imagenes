import cv2
import os
import numpy as np

data_path = 'C:/Users/marip/OneDrive/Documentos/TMPI/2doParcial/Practica_9/data'
emotions = ['feliz', 'serio', 'triste']
labels = []
faces_data = []

for label, emotion in enumerate(emotions):
    emotion_path = os.path.join(data_path, emotion)
    for image_name in os.listdir(emotion_path):
        image_path = os.path.join(emotion_path, image_name)
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if image is not None:
            image = cv2.resize(image, (150, 150))
            faces_data.append(image)
            labels.append(label)

# Entrena el modelo LBPH
reconocedor = cv2.face.LBPHFaceRecognizer_create()
#reconocedor = cv2.face.FisherFaceRecognizer_create()
#reconocedor = cv2.face.EigenFaceRecognizer_create()
reconocedor.train(faces_data, np.array(labels))
reconocedor.save('C:/Users/marip/OneDrive/Documentos/TMPI/2doParcial/Practica_9/modeloLBPHFaces.xml')

print("Entrenamiento completado correctamente")