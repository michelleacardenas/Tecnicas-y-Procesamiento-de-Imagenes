import cv2
import numpy as np
import matplotlib.pyplot as plt

img = cv2.imread(r'C:\Users\marip\OneDrive\Documentos\TMPI\Practica6/img.JPG')

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

img = cv2.medianBlur(gray, 5)

_, th1 = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

th2 = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 11, 2)

th3 = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)

titles = ['Original', 'Threshold 127', 'Adaptative Mean', 'Adaptative Gaussian']
imagenes = [gray, th1, th2, th3]

for i in range(4):
    plt.subplot(2, 2, i+1)
    plt.imshow(imagenes[i], cmap='gray')
    plt.title(titles[i])
    plt.xticks([]), plt.yticks([])

    plt.show()
