import cv2
import numpy as np

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Umbralización Simple
    _, thresholded_image = cv2.threshold(frame, 127, 255, cv2.THRESH_BINARY)
    cv2.imshow("Umbralizacion Simple", thresholded_image)
    
    # Umbralización Inversa
    _, thresholded_inv = cv2.threshold(frame, 127, 255, cv2.THRESH_BINARY_INV)
    cv2.imshow("Umbralizacion Inversa", thresholded_inv)
    
    # Umbralización con Otsu
    _, otsu_thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cv2.imshow("Umbralizacion Otsu", otsu_thresh)
    
    # Umbralización Adaptativa
    adaptive_thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 11, 2)
    cv2.imshow("Umbralizacion Adaptativa", adaptive_thresh)
    
    # Umbralización de Borde
    edges = cv2.Canny(frame, 100, 200)
    _, edges_threshold = cv2.threshold(edges, 127, 255, cv2.THRESH_BINARY)
    cv2.imshow("Umbralizacion de Borde", edges_threshold)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
