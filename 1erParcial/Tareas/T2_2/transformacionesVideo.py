import cv2
import numpy as np

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Escalado
    scaled_image = cv2.resize(frame, (500, 500))
    cv2.imshow("Escalado", scaled_image)
    
    # Rotación
    matrix = cv2.getRotationMatrix2D((frame.shape[1]//2, frame.shape[0]//2), 45, 1)
    rotated_image = cv2.warpAffine(frame, matrix, (frame.shape[1], frame.shape[0]))
    cv2.imshow("Rotada", rotated_image)
    
    # Traslación
    matrix = np.float32([[1, 0, 50], [0, 1, 100]])
    translated_image = cv2.warpAffine(frame, matrix, (frame.shape[1], frame.shape[0]))
    cv2.imshow("Traslacion", translated_image)
    
    # Escala de grises
    gray_image = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    cv2.imshow("Escala de grises", gray_image)
    
    # Deformación (Perspectiva)
    h, w = frame.shape[:2]
    pts1 = np.float32([[50,50], [w-50,50], [50,h-50], [w-50,h-50]])
    pts2 = np.float32([[10,100], [w-100,50], [100,h-100], [w-50,h-50]])
    matrix = cv2.getPerspectiveTransform(pts1, pts2)
    warped_image = cv2.warpPerspective(frame, matrix, (w, h))
    cv2.imshow("Deformada", warped_image)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
