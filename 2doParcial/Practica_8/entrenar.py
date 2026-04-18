import cv2
import numpy as np
import os
import time

def obtener_modelo(metodo, face_data, etiquetas):
    if metodo == 'EigenFaces':
        reconocedor = cv2.face.EigenFaceRecognizer_create()
    if metodo == 'FisherFaces':
        reconocedor = cv2.face.FisherFaceRecognizer_create()
    if metodo == 'LBPHFaces':
        reconocedor = cv2.face.LBPHFaceRecognizer_create()

    print("Entrenando " + metodo)
    inicio = time.time()
    reconocedor.train(face_data, np.array(etiquetas))
    t_entrenamiento = time.time() - inicio
    print("Tiempo Entrenando " + str(t_entrenamiento))
    reconocedor.write("modelo" + metodo + ".xml")

data_path = 'C:/Users/marip/OneDrive/Documentos/TMPI/2doParcial/Practica_8/data'
individuo_list = os.listdir(data_path)

print('Lista de personas', individuo_list)

etiquetas = []
face_data = []
label = 0

for name_dir in individuo_list:
    person_path = data_path + "/" + name_dir
    print('Leyendo imagenes de', name_dir)
    for file_name in os.listdir(person_path):
        etiquetas.append(label)
        face_data.append(cv2.imread(person_path + "/" + file_name, 0))
    label += 1  # CORREGIDO aquí

# Entrenar el modelo que quieras
obtener_modelo('EigenFaces', face_data, etiquetas) 
#obtener_modelo('FisherFaces', face_data, etiquetas)
#obtener_modelo('LBPHFaces', face_data, etiquetas)
