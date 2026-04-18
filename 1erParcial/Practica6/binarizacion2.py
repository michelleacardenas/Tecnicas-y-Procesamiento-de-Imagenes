import cv2
import numpy as np
import matplotlib.pyplot as plt

cap = cv2.VideoCapture(0)

while (True):
    ret, frame = cap.read()

    if not ret:
        break

    img = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    img = cv2.medianBlur(img, 5)

    _, th1 = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)

    th2 = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 11, 2)

    th3 = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)

    cv2.imshow('Original', frame)
    cv2.imshow('Threshold 127', th1)
    cv2.imshow('Adaptative Mean', th2)
    cv2.imshow('Adaptative Gaussian', th3)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


cap.release()
cv2.destroyAllWindows()        