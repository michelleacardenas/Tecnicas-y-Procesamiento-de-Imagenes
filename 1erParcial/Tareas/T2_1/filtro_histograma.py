import cv2
import numpy as np
import matplotlib.pyplot as plt

#calcula y muestra histogramas
def mostrar_histograma(img, titulo="Histograma"):
    plt.figure()
    if len(img.shape) == 2: 
        plt.hist(img.ravel(), 256, [0, 256], color='black')
    else:  
        colores = ('b', 'g', 'r')
        for i, col in enumerate(colores):
            plt.hist(img[:, :, i].ravel(), 256, [0, 256], color=col)
    plt.title(titulo)
    plt.xlabel('Intensidad')
    plt.ylabel('Frecuencia')
    plt.show()

video = cv2.VideoCapture(0)

while True:
    ret, frame = video.read()
    if frame is None:
        print("No se pudo cargar el video")
    else:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # 1. Filtro Suavizado (Blur)
        blur_image = cv2.blur(frame, (5, 5))
        cv2.imshow('Imagen Blur', blur_image)
        mostrar_histograma(blur_image, "Histograma Blur")

        # 2. Filtro Negativo
        negativo = 255 - frame
        cv2.imshow('Imagen Negativa', negativo)
        mostrar_histograma(negativo, "Histograma Negativo")

        # 3. Filtro Pencil Sketch
        gris, colo = cv2.pencilSketch(frame, sigma_s=60, sigma_r=0.7, shade_factor=0.02)
        cv2.imshow('Imagen Gris', gris)
        mostrar_histograma(gris, "Histograma Sketch Gris")
        cv2.imshow('Imagen Color', colo)
        mostrar_histograma(colo, "Histograma Sketch Color")

        # 4. Filtro Sepia
        sepia = cv2.transform(frame, np.matrix([[0.272, 0.534, 0.131],
                                                [0.333, 0.286, 0.168],
                                                [0.393, 0.769, 0.189]]))
        sepia = np.clip(sepia, 0, 255).astype(np.uint8)
        cv2.imshow('Imagen Sepia', sepia)
        mostrar_histograma(sepia, "Histograma Sepia")

        # 5. Filtro Cartoon
        borde = cv2.bitwise_not(cv2.Canny(frame, 100, 200))
        dst = cv2.edgePreservingFilter(frame, flags=2, sigma_s=64, sigma_r=0.25)
        cartoon = cv2.bitwise_and(dst, dst, mask=borde)
        cv2.imshow('Imagen Cartoon', cartoon)
        mostrar_histograma(cartoon, "Histograma Cartoon")

        # 6. Filtro Sobel
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=5)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=5)
        sobel = cv2.convertScaleAbs(np.sqrt(sobelx**2 + sobely**2))
        cv2.imshow('Imagen Sobel', sobel)
        mostrar_histograma(sobel, "Histograma Sobel")

        # 7. Filtro de Mediana
        mediana = cv2.medianBlur(frame, 5)
        cv2.imshow('Imagen Mediana', mediana)
        mostrar_histograma(mediana, "Histograma Mediana")

        # 8. Filtro Bilateral
        bilateral = cv2.bilateralFilter(frame, 9, 75, 75)
        cv2.imshow('Imagen Bilateral', bilateral)
        mostrar_histograma(bilateral, "Histograma Bilateral")

        # 9. Filtro de Alto Contraste
        alpha = 2.0  # Contraste
        beta = 0  # Brillo
        alto_contraste = cv2.convertScaleAbs(frame, alpha=alpha, beta=beta)
        cv2.imshow('Imagen Alto Contraste', alto_contraste)
        mostrar_histograma(alto_contraste, "Histograma Alto Contraste")

        # 10. Filtro Envejecido
        envejecido = cv2.applyColorMap(frame, cv2.COLORMAP_PINK)
        cv2.imshow('Imagen Envejecida', envejecido)
        mostrar_histograma(envejecido, "Histograma Envejecido")

        # 11. Filtro de Inversión de Colores
        inverso = cv2.bitwise_not(frame)
        cv2.imshow('Imagen Invertida', inverso)
        mostrar_histograma(inverso, "Histograma Invertido")

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

video.release()
cv2.destroyAllWindows()
