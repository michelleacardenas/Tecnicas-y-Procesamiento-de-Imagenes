import cv2
import numpy as np

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    #Segmentación por Umbral (Umbralización Simple)
    _, segmented_image = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    cv2.imshow("Segmentacion por Umbral", segmented_image)
    
    #Segmentación por Contornos
    edges = cv2.Canny(gray, 100, 200)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    frame_contours = frame.copy()
    cv2.drawContours(frame_contours, contours, -1, (0, 255, 0), 3)
    cv2.imshow("Segmentacion por Contornos", frame_contours)
    
    #Segmentación ROI (Región de Interés)
    roi = frame[50:200, 100:300]
    cv2.imshow("Segmentacion ROI", roi)
    
    #Segmentación por Color (detectando un rango de verde en HSV)
    hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower = np.array([35, 43, 46])
    upper = np.array([99, 255, 255])
    mask = cv2.inRange(hsv_frame, lower, upper)
    segmented_color = cv2.bitwise_and(frame, frame, mask=mask)
    cv2.imshow("Segmentacion por Color", segmented_color)
    
    #Segmentación Adaptativa
    adaptive_thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 11, 2)
    cv2.imshow("Segmentacion Adaptativa", adaptive_thresh)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
