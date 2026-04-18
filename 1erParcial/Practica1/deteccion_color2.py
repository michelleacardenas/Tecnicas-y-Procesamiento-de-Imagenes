import cv2
import numpy as np

video = cv2.VideoCapture(0)

yellow_bajo = np.array([15, 100, 100], np.uint8)
yellow_alto = np.array([45, 255,255], np.uint8)

green_bajo = np.array([46, 100, 100], np.uint8)
green_alto = np.array([90, 255,255], np.uint8)

blue_bajo = np.array([91, 100, 100], np.uint8)
blue_alto = np.array([130, 255,255], np.uint8)

red_bajo1 = np.array([0, 100, 100], np.uint8)
red_alto1 = np.array([10, 255,255], np.uint8)

red_bajo2 = np.array([175, 100, 100], np.uint8)
red_alto2 = np.array([180, 255,255], np.uint8)

while(True):
    ref, frame = video.read()
    if ref == True:
        hsv= cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        mask_red1 = cv2.inRange(hsv, red_bajo2, red_alto2)
        mask_redBis1 = cv2.bitwise_and(frame, frame, mask = mask_red1)

        cv2.imshow('red1', mask_red1)
        cv2.imshow('redBis1', mask_redBis1)

        mask_blue = cv2.inRange(hsv, blue_bajo, blue_alto)
        mask_blueBis = cv2.bitwise_and(frame, frame, mask = mask_blue)

        cv2.imshow('blue', mask_blue)
        cv2.imshow('blueBis', mask_blueBis)
        
        mask_green = cv2.inRange(hsv, green_bajo, green_alto)
        mask_greenBis = cv2.bitwise_and(frame, frame, mask = mask_green)

        cv2.imshow('green', mask_green)
        cv2.imshow('greenBis', mask_greenBis)

        mask_yellow = cv2.inRange(hsv, yellow_bajo, yellow_alto)
        mask_yellowBis = cv2.bitwise_and(frame, frame, mask = mask_yellow)

        cv2.imshow('yellow', mask_yellow)
        cv2.imshow('yellowBis', mask_yellowBis)
        cv2.imshow('original', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'): 
        break

video.release()
cv2.destroyAllWindows()