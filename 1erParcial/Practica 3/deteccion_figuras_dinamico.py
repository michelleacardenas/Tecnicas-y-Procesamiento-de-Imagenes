import cv2
import numpy as np

def FigColor(figura_hsv):
    color_ranges = {
        'yellow': ([15, 100, 100], [45, 255, 255]),
        'green': ([46, 100, 100], [90, 255, 255]),
        'blue': ([91, 100, 100], [130, 255, 255]),
        'red': ([0, 100, 100], [10, 255, 255]),
        'red2': ([175, 100, 100], [180, 255, 255])
    }
    
    color = 'x'
    max_area = 0
    
    for key, (low, high) in color_ranges.items():
        mask = cv2.inRange(figura_hsv, np.array(low, np.uint8), np.array(high, np.uint8))
        cntrs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for c in cntrs:
            area = cv2.contourArea(c)
            if area > max_area:
                max_area = area
                color = 'rojo' if 'red' in key else key
    
    return color

def figura(contorno):
    epsilon = 0.02 * cv2.arcLength(contorno, True)
    aprox = cv2.approxPolyDP(contorno, epsilon, True)
    num_vertices = len(aprox)
    
    if num_vertices == 3:
        return 'triangulo'
    elif num_vertices == 4:
        x, y, w, h = cv2.boundingRect(aprox)
        aspect_ratio = float(w) / h
        return 'cuadrado' if 0.9 <= aspect_ratio <= 1.1 else 'rectangulo'
    elif num_vertices == 5:
        return 'pentagono'
    elif num_vertices == 6:
        return 'hexagono'
    else:
        return 'circulo'

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gris = cv2.GaussianBlur(gris, (5, 5), 0)
    canny = cv2.Canny(gris, 50, 150)
    canny = cv2.dilate(canny, np.ones((3,3), np.uint8), iterations=1)
    
    contornos, _ = cv2.findContours(canny, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    img_hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    
    for c in contornos:
        x, y, w, h = cv2.boundingRect(c)
        img_aux = np.zeros(frame.shape[:2], dtype='uint8')
        cv2.drawContours(img_aux, [c], -1, 255, -1)
        mask_hsv = cv2.bitwise_and(img_hsv, img_hsv, mask=img_aux)
        descripcion = figura(c) + ' ' + FigColor(mask_hsv)
        cv2.putText(frame, descripcion, (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
    
    cv2.imshow('Detección de Figuras en Tiempo Real', frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()