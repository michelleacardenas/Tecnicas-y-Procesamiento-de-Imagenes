import cv2
import numpy as np

datos = np.array([[150, 120, 130], [200, 100, 170], [100, 80, 90], [250, 240, 230], 
                  [160, 140, 150], [90, 70, 80]], dtype=np.float32)
etiquetas = np.array([[0], [1], [0], [1], [0], [0]], dtype=np.float32)

rna = cv2.ml.ANN_MLP_create()
rna.setLayerSizes(np.array([3, 5, 1], dtype=np.int32))
rna.setActivationFunction(cv2.ml.ANN_MLP_SIGMOID_SYM, 1, 1)
rna.setTrainMethod(cv2.ml.ANN_MLP_BACKPROP, 0.1, 0.1)
rna.setTermCriteria((cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 1000, 0.01))
rna.train(datos, cv2.ml.ROW_SAMPLE, etiquetas)

imagen = cv2.imread(r'C:\Users\marip\OneDrive\Documentos\TMPI\Practica7\catdog1.jpg')
if imagen is None:
    print("Error: No se pudo cargar la imagen.")
    exit()

copia_imagen = imagen.copy()
roi = (0, 0, 0, 0)

def seleccionar_roi(event, x, y, flags, param):
    global roi
    if event == cv2.EVENT_LBUTTONDOWN:
        roi = cv2.selectROI('Imagen original', copia_imagen, False, False)
        cv2.destroyWindow('Imagen original')

cv2.imshow('Imagen original', copia_imagen)
cv2.setMouseCallback('Imagen original', seleccionar_roi)
cv2.waitKey(0)

x, y, w, h = roi

if w == 0 or h == 0:
    print("Error: No se seleccionó una región válida.")
    exit()

region_seleccionada = imagen[y:y+h, x:x+w]
pixeles = region_seleccionada.reshape((-1, 3)).astype(np.float32)

promedio_color = np.mean(pixeles, axis=0).reshape(1, -1).astype(np.float32)

_, resultado = rna.predict(promedio_color)
clasificacion = 'Perro' if resultado[0][0] < 0.5 else 'Gato'

cv2.putText(imagen, f'Clasificacion: {clasificacion}', (x, y - 10), 
            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

cv2.imshow('Clasificacion ROI', imagen)
cv2.waitKey(0)
cv2.destroyAllWindows()