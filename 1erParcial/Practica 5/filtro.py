import cv2
import numpy as np

imagen = cv2.imread(r'C:\Users\marip\OneDrive\Documentos\TMPI\Practica 5/img.JPG')

if imagen is None:
    print("No se pudo cargar la imagen")
else:
    #filtro suavizado
    blur_image = cv2.blur(imagen, (5,5))

    cv2.imshow('Imagen Original', imagen)
    cv2.imshow('Imagen Blur', blur_image)

    #Filtro negativo
    row,col, _ = imagen.shape
    negativo = np.zeros((row,col,3), dtype=np.uint8)
    for a in range(0,row):
        for b in range(0,col):
            negativo[a,b,:] = 255 - imagen[a,b,:]
    cv2.imshow('Imagen Negativa', negativo)

    #Filtro pencilSketch
    gris, colo = cv2.pencilSketch(imagen, sigma_s=60, sigma_r=0.7, shade_factor=0.02)
    cv2.imshow('Imagen Gris', gris)
    cv2.imshow('Imagen Color', colo)

    #Filtro sepia
    copia = imagen.copy()
    copia = cv2.transform(copia, np.matrix([[0.272,0.534,0.131]
                                           ,[0.333,0.286,0.168]
                                           ,[0.393,0.769,0.189]]))
    copia[np.where(copia>255)] = 255
    copia = np.array(copia,dtype=np.uint8)
    cv2.imshow('Imagen Sepia', copia)

    #Filtro cartoon
    borde = cv2.bitwise_not(cv2.Canny(imagen, 100,200))
    grisB =cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
    grisB = cv2.medianBlur(grisB,5)
    borde2 = cv2.adaptiveThreshold(grisB, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 7,7)
    

    cv2.waitKey()
    cv2.destroyAllWindows()