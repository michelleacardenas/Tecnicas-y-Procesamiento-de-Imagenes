import cv2
import numpy as np

datos = np.array([[100,150], [200,250], [300,350],
                  [400,450], [500,550]], dtype=np.float32)

etiquetas = np.array([[0], [1], [0], [1], [0]], dtype=np.float32)

rna = cv2.ml.ANN_MLP_create()
rna.setLayerSizes(np.array([2,5,1]))
rna.setActivationFunction(cv2.ml.ANN_MLP_SIGMOID_SYM, 1, 1)
rna.setTrainMethod(cv2.ml.ANN_MLP_BACKPROP, 0.1, 0.1)
rna.setTermCriteria((cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 1000, 0.01))
rna.train(datos, cv2.ml.ROW_SAMPLE, etiquetas)

nueva_muestra = np.array([[350, 400]], dtype=np.float32)
_, resultado = rna.predict(nueva_muestra)

print(f"Resultado de la predicción: {resultado}")

imagen = cv2.imread(r'C:\Users\marip\OneDrive\Documentos\TMPI\Practica7\gato.jpeg')
grises = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)

bordes = cv2.Canny(grises, 100, 200)
puntos = np.column_stack(np.where(bordes > 0)).astype(np.float32)

_, clasificacion = rna.predict(puntos)

for (x,y), clas in zip(puntos, clasificacion):
    color = (0,255,0) if clas >0.5 else (0,0,255)
    cv2.circle(imagen, (int(y), int(x)), 5, color, -1)

cv2.imshow('Clasificacion con RNA ', imagen)
cv2.waitKey(0)
cv2.destroyAllWindows()    