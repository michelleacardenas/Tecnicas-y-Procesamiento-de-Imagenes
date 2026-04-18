import cv2
import numpy as np

video = cv2.VideoCapture(0)

while True:
    ret, frame = video.read()
    if frame is None:
        print("No se pudo cargar el video")
    else:
        #filtro suavizado
        blur_image = cv2.blur(frame, (5,5))

        cv2.imshow('Imagen Original', frame)
        cv2.imshow('Imagen Blur', blur_image)

        #Filtro negativo
        row,col, _ = frame.shape
        negativo = np.zeros((row,col,3), dtype=np.uint8)
        for a in range(0,row):
            for b in range(0,col):
                negativo[a,b,:] = 255 - frame[a,b,:]
        cv2.imshow('Imagen Negativa', negativo)

        #Filtro pencilSketch
        gris, colo = cv2.pencilSketch(frame, sigma_s=60, sigma_r=0.7, shade_factor=0.02)
        cv2.imshow('Imagen Gris', gris)
        cv2.imshow('Imagen Color', colo)

        #Filtro sepia
        copia = frame.copy()
        copia = cv2.transform(copia, np.matrix([[0.272,0.534,0.131]
                                            ,[0.333,0.286,0.168]
                                            ,[0.393,0.769,0.189]]))
        copia[np.where(copia>255)] = 255
        copia = np.array(copia,dtype=np.uint8)
        cv2.imshow('Imagen Sepia', copia)

        #Filtro cartoon
        borde = cv2.bitwise_not(cv2.Canny(frame, 100,200))
        grisB =cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        grisB = cv2.medianBlur(grisB,5)
        borde2 = cv2.adaptiveThreshold(grisB, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 7,7)
        dst = cv2.edgePreservingFilter(frame,flags=2, sigma_s=64, sigma_r=0.25)
        cartoon1 = cv2.bitwise_and(dst, dst, mask=borde)
        cartoon2 = cv2.bitwise_and(dst, dst, mask=borde2)

        cv2.imshow('Imagen Cartoon1', cartoon1)
        cv2.imshow('Imagen Cartoon2', cartoon2)

        #Mascara borde sobel
        sobelx = cv2.Sobel(gris, cv2.CV_64F,1,0,ksize=5)
        sobely = cv2.Sobel(gris, cv2.CV_64F,0,1,ksize=5)
        gradiente = np.sqrt(sobelx*2+sobely*2)
        cv2.imshow('Imagen Sobel', gradiente)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

video.release()
cv2.destroyAllWindows()