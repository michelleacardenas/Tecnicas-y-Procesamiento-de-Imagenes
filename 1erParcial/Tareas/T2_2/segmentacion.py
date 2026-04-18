import cv2
import numpy as np

image = cv2.imread(r'C:\Users\marip\OneDrive\Documentos\TMPI\Tareas\T2_2\img.JPG')

#Segmentación por Umbral (Umbralización Simple)
_, segmented_image = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY)
cv2.imshow("Segmentacion por umbral", segmented_image)

#Segmentación por Contornos
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
edges = cv2.Canny(gray, 100, 200)
contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
cv2.drawContours(image, contours, -1, (0, 255, 0), 3)
cv2.imshow("Segmentacion por contornos", image)

#Segmentación ROI
roi = image[50:200, 100:300]
cv2.imshow("Segmentacion ROI", roi)

#Segmentación por Color
hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
lower = np.array([35, 43, 46])
upper = np.array([99, 255, 255])
mask = cv2.inRange(hsv_image, lower, upper)
segmented_image = cv2.bitwise_and(image, image, mask=mask)
cv2.imshow("Segmentacion por color", segmented_image)

#Segmentación Adaptativa
adaptive_thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 11, 2)
cv2.imshow("Segmentacion Adaptativa", adaptive_thresh)

key = cv2.waitKey(0)
if key == ord('q'):
    cv2.destroyAllWindows()

cv2.waitKey(0)
cv2.destroyAllWindows()