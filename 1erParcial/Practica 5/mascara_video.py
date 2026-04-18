import cv2
import numpy as np

video = cv2.VideoCapture(0)

def mostrar_imagen_y_mascara(frame, mascara, num):
    mascara = mascara.astype(np.uint8)
    mascara_color = cv2.cvtColor(mascara, cv2.COLOR_GRAY2BGR)
    mascara_color[:, :, 1:3] = 0

    cv2.imshow(f'Imagen Original - {num}', frame)
    cv2.imshow(f'Imagen Mascara - {num}', mascara_color)

while True:
    ret, frame = video.read()
    if not ret:
        print("No se pudo acceder a la cámara")
        break

    # Máscara rectangular
    x, y, w, h = 100, 100, 200, 150
    mascara_rectangular = np.zeros(frame.shape[:2], dtype=np.uint8)
    cv2.rectangle(mascara_rectangular, (x, y), (x + w, y + h), 255, -1)
    mostrar_imagen_y_mascara(frame, mascara_rectangular, 1)

    # Máscara circular
    centro = (200, 200)
    radio = 100
    mascara_circular = np.zeros(frame.shape[:2], dtype=np.uint8)
    cv2.circle(mascara_circular, centro, radio, 255, -1)
    mostrar_imagen_y_mascara(frame, mascara_circular, 2)

    # Máscara elíptica
    mascara_eliptica = np.zeros(frame.shape[:2], dtype=np.uint8)
    cv2.ellipse(mascara_eliptica, (150, 100), (80, 50), 0, 0, 360, 255, -1)
    mostrar_imagen_y_mascara(frame, mascara_eliptica, 3)

    # Máscara aleatoria
    mascara_aleatoria = np.random.randint(0, 2, size=frame.shape[:2], dtype=np.uint8) * 255
    mostrar_imagen_y_mascara(frame, mascara_aleatoria, 4)

    # Máscara borde Canny
    img_gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    bordes_canny = cv2.Canny(img_gris, 100, 200)
    mostrar_imagen_y_mascara(frame, bordes_canny, 5)

    # Máscara borde Sobel
    sobelx = cv2.Sobel(img_gris, cv2.CV_64F, 1, 0, ksize=5)
    sobely = cv2.Sobel(img_gris, cv2.CV_64F, 0, 1, ksize=5)
    gradiente = np.sqrt(sobelx ** 2 + sobely ** 2)
    _, mascara_sobel = cv2.threshold(gradiente, 50, 255, cv2.THRESH_BINARY)
    mostrar_imagen_y_mascara(frame, mascara_sobel, 6)

    # Máscara umbral adaptativo
    mascara_umbral_adaptativo = cv2.adaptiveThreshold(img_gris, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 11, 2)
    mostrar_imagen_y_mascara(frame, mascara_umbral_adaptativo, 7)

    # Máscara distancia euclidiana
    dist_transform = cv2.distanceTransform(img_gris, cv2.DIST_L2, 5)
    _, mascara_euclidiana = cv2.threshold(dist_transform, 0.7 * dist_transform.max(), 255, 0)
    mostrar_imagen_y_mascara(frame, mascara_euclidiana, 8)

    # Máscara borde Sobel 2
    sobelx = cv2.Sobel(img_gris, cv2.CV_64F, 0, 1, ksize=3)
    sobely = cv2.Sobel(img_gris, cv2.CV_64F, 1, 0, ksize=3)
    gradiente = np.sqrt(sobelx ** 2 + sobely ** 2)
    _, mascara_sobel2 = cv2.threshold(gradiente, 25, 100, cv2.THRESH_BINARY)
    mostrar_imagen_y_mascara(frame, mascara_sobel2, 9)

    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

video.release()
cv2.destroyAllWindows()
