import cv2
import numpy as np

image = cv2.imread(r'C:\Users\marip\OneDrive\Documentos\TMPI\Tareas\T2_2\img.JPG')

#Escalado
scaled_image = cv2.resize(image, (500, 500))
cv2.imshow("Escalado", scaled_image)

#Rotación
matrix = cv2.getRotationMatrix2D((250, 250), 45, 1)
rotated_image = cv2.warpAffine(image, matrix, (image.shape[1], image.shape[0]))
cv2.imshow("Rotada", rotated_image)

#Traslación
matrix = np.float32([[1, 0, 50], [0, 1, 100]])
translated_image = cv2.warpAffine(image, matrix, (image.shape[1], image.shape[0]))
cv2.imshow("Traslacion", translated_image)

#Escala de grises
gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
cv2.imshow("Escala de grises", gray_image)

#Deformación (Perspectiva)
pts1 = np.float32([[50,50], [200,50], [50,200], [200,200]])
pts2 = np.float32([[10,100], [200,50], [100,250], [250,250]])
matrix = cv2.getPerspectiveTransform(pts1, pts2)
warped_image = cv2.warpPerspective(image, matrix, (image.shape[1], image.shape[0]))
cv2.imshow("Deformada", warped_image)

key = cv2.waitKey(0)
if key == ord('q'):
    cv2.destroyAllWindows()

cv2.waitKey(0)
cv2.destroyAllWindows()