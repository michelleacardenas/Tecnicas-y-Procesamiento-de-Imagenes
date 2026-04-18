import cv2
import numpy as np
import matplotlib.pyplot as plt

def get_detected_colors(hsv_frame):
    color_ranges = {
        "Rojo": [(np.array([0, 100, 100], np.uint8), np.array([10, 255, 255], np.uint8)),
                  (np.array([175, 100, 100], np.uint8), np.array([180, 255, 255], np.uint8))],
        "Amarillo": [(np.array([15, 100, 100], np.uint8), np.array([45, 255, 255], np.uint8))],
        "Verde": [(np.array([46, 100, 100], np.uint8), np.array([90, 255, 255], np.uint8))],
        "Azul": [(np.array([91, 100, 100], np.uint8), np.array([130, 255, 255], np.uint8))],
        "Morado": [(np.array([131, 100, 100], np.uint8), np.array([160, 255, 255], np.uint8))],
        "Rosa": [(np.array([161, 100, 100], np.uint8), np.array([174, 255, 255], np.uint8))]
    }
    
    detected_colors = []
    for color, ranges in color_ranges.items():
        for lower, upper in ranges:
            mask = cv2.inRange(hsv_frame, lower, upper)
            if np.any(mask):
                detected_colors.append(color)
                break 
    
    return detected_colors

def process_frame(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    
    #contornos
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(frame, contours, -1, (0, 255, 0), 2)
    
    detected_colors = get_detected_colors(hsv)
    color_text = ", ".join(detected_colors) if detected_colors else "Desconocido"
    
    cv2.putText(frame, f"Colores: {color_text}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    
    return frame, edges

def show_histogram(image, title):
    colors = ('b', 'g', 'r')
    plt.figure()
    plt.title(title)
    plt.xlabel("Intensidad de pixeles")
    plt.ylabel("Cantidad de pixeles")
    for i, color in enumerate(colors):
        hist = cv2.calcHist([image], [i], None, [256], [0, 256])
        plt.plot(hist, color=color)
    plt.xlim([0, 256])
    plt.show()


cap = cv2.VideoCapture(0)
    
while True:
    ret, frame = cap.read()
    if not ret:
        break
        
    processed_frame, edges = process_frame(frame)
        
    cv2.imshow('Deteccion de Mano', processed_frame)
    cv2.imshow('Bordes', edges)
        
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('h'):
        show_histogram(frame, "Histograma del Fondo y Luz")
    
cap.release()
cv2.destroyAllWindows()