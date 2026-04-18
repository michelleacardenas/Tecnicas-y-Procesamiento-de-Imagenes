import cv2
import numpy as np

video = cv2.VideoCapture(0)

while True:
    ret, frame = video.read()
    if frame is None:
        print("No se pudo cargar el video")
        break

    #Filtro 1: Suavizado (Blur)
    blur_image = cv2.blur(frame, (5, 5))
    
    #Filtro 2: Negativo
    negativo = 255 - frame

    #Filtro 3: Pencil Sketch
    gris, colo = cv2.pencilSketch(frame, sigma_s=60, sigma_r=0.7, shade_factor=0.02)

    #Filtro 4: Sepia
    sepia = np.array(frame, dtype=np.float64)
    sepia = cv2.transform(sepia, np.matrix([[0.272, 0.534, 0.131],
                                            [0.333, 0.286, 0.168],
                                            [0.393, 0.769, 0.189]]))
    sepia[np.where(sepia > 255)] = 255  # Limita valores a 255
    sepia = np.array(sepia, dtype=np.uint8)

    #Filtro 5: Cartoon
    borde = cv2.bitwise_not(cv2.Canny(frame, 100, 200))
    grisB = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    grisB = cv2.medianBlur(grisB, 5)
    borde2 = cv2.adaptiveThreshold(grisB, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 7, 7)
    dst = cv2.edgePreservingFilter(frame, flags=2, sigma_s=64, sigma_r=0.25)
    cartoon = cv2.bitwise_and(dst, dst, mask=borde)

    #Filtro 6: Sobel (Detección de Bordes)
    sobelx = cv2.Sobel(grisB, cv2.CV_64F, 1, 0, ksize=5)
    sobely = cv2.Sobel(grisB, cv2.CV_64F, 0, 1, ksize=5)
    sobel = cv2.convertScaleAbs(np.sqrt(sobelx**2 + sobely**2))

    #Filtro 7: Gaussiano (Desenfoque)
    gaussiano = cv2.GaussianBlur(frame, (5, 5), 0)

    #Filtro 8: Bilateral (Preservando Bordes)
    bilateral = cv2.bilateralFilter(frame, 9, 75, 75)

    #Filtro 9: Laplaciano (Detección de Bordes)
    laplaciano = cv2.Laplacian(grisB, cv2.CV_64F)
    laplaciano = cv2.convertScaleAbs(laplaciano)

    #Filtro 10: Alto Contraste (CLAHE)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    alto_contraste = clahe.apply(grisB)

    cv2.imshow('Original', frame)
    cv2.imshow('Blur', blur_image)
    cv2.imshow('Negativo', negativo)
    cv2.imshow('Pencil Sketch Gris', gris)
    cv2.imshow('Pencil Sketch Color', colo)
    cv2.imshow('Sepia', sepia)
    cv2.imshow('Cartoon', cartoon)
    cv2.imshow('Sobel', sobel)
    cv2.imshow('Gaussiano', gaussiano)
    cv2.imshow('Bilateral', bilateral)
    cv2.imshow('Laplaciano', laplaciano)
    cv2.imshow('Alto Contraste (CLAHE)', alto_contraste)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

video.release()
cv2.destroyAllWindows()
