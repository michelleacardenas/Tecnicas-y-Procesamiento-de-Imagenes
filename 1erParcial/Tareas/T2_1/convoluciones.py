import cv2
import numpy as np

video = cv2.VideoCapture(0)

while True:
    ret, frame = video.read()
    if frame is None:
        print("No se pudo cargar el video")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    #Definir Kernels
    kernels = {
        "Promedio": np.ones((5, 5), np.float32) / 25,
        "Gaussiano": cv2.getGaussianKernel(5, 0) @ cv2.getGaussianKernel(5, 0).T,
        "Realce": np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]]),
        "Laplaciano": np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]]),
        "Sobel X": np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]),
        "Sobel Y": np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]]),
        "Realce de Bordes": np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]]),
        "Emboss": np.array([[-2, -1, 0], [-1, 1, 1], [0, 1, 2]]),
        "Sharpen": np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]]),
        "Paso Alto": np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])
    }

    #Aplica cada convolución
    resultados = {nombre: cv2.filter2D(gray, -1, kernel) for nombre, kernel in kernels.items()}

    #imágenes originales y filtradas
    cv2.imshow("Original", gray)
    for nombre, resultado in resultados.items():
        cv2.imshow(nombre, resultado)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

video.release()
cv2.destroyAllWindows()
