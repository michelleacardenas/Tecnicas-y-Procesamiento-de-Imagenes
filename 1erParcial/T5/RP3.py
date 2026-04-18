import cv2

cara_cascada = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

imagen = cv2.imread(r'C:\Users\marip\OneDrive\Documentos\TMPI\T5\personas.jpg')

grises = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)

caras = cara_cascada.detectMultiScale(grises, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

for (x, y, w, h) in caras:
    cv2.rectangle(imagen, (x, y), (x+w, y+h), (255, 0, 0), 2)

cv2.imshow('Reconocimiento de Caras', imagen)
cv2.waitKey(0)
cv2.destroyAllWindows()