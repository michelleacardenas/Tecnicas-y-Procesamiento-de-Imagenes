import cv2
 
#leer imagen
img= cv2.imread(r"C:\Users\marip\OneDrive\Documentos\TMPI\Practica1\img.jpg")
 
#mostrar imagen
cv2.imshow('img', img)
cv2.waitKey(0)
 
#convertir imagen en escala de grises
gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
cv2.imshow('img en gris', gris)
cv2.waitKey(0)
 
#convertir imagen a espacio de color HSV
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
cv2.imshow('img en hsv', hsv)
cv2.waitKey(0)
 
#convertir imagen a espacio de color YUV
yuv = cv2.cvtColor(img, cv2.COLOR_BGR2YUV)
cv2.imshow('ciudad en yuv', yuv)
cv2.waitKey(0)
 
#convertir imagen a espacio de color YCrCb
ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
cv2.imshow('ciudad en ycrcb', ycrcb)
cv2.waitKey(0)
 
#dividir la imagen en canales de color (RGB)
b, g, r = cv2.split(img)
cv2.imshow('blue', b)
cv2.imshow('green',g)
cv2.imshow('red', r)
cv2.waitKey(0)
 
#fusionar los canales de color
src = cv2.merge ([r,g,b])
cv2.imshow('merge', src)
cv2.waitKey(0)
 
#cerrar todas las ventanas
cv2.destroyAllWindows()