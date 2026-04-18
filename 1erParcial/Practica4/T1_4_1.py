import cv2

#1 diferentes modelos de color
imagen_rgb = cv2.imread("imagen_rgb.jpg")
cv2.imshow('1- imagen rgb', imagen_rgb)
cv2.waitKey(0)

gris = cv2.cvtColor(imagen_rgb, cv2.COLOR_BGR2GRAY)
cv2.imshow('imagen en gris', gris)
cv2.waitKey(0)

hsv = cv2.cvtColor(imagen_rgb, cv2.COLOR_BGR2HSV)
cv2.imshow('img en hsv', hsv)
cv2.waitKey(0)
 
yuv = cv2.cvtColor(imagen_rgb, cv2.COLOR_BGR2YUV)
cv2.imshow('img en yuv', yuv)
cv2.waitKey(0)
 
ycrcb = cv2.cvtColor(imagen_rgb, cv2.COLOR_BGR2YCrCb)
cv2.imshow('img en ycrcb', ycrcb)
cv2.waitKey(0)
 
b, g, r = cv2.split(imagen_rgb)
cv2.imshow('blue', b)
cv2.imshow('green',g)
cv2.imshow('red', r)
cv2.waitKey(0)

src = cv2.merge ([r,g,b])
cv2.imshow('fusion rgb', src)
cv2.waitKey(0)
 
cv2.destroyAllWindows()

#Michelle
