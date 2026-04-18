import cv2

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

imagen = cv2.imread(r'C:\Users\marip\OneDrive\Documentos\TMPI\T5\emociones.jpg')

gray = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)

faces = face_cascade.detectMultiScale(gray, 1.3, 5)

# Función simplificada para detectar la "emocion" basada en la forma de la boca
def detectar_emocion(face):
    if face[2] > 100:  # Si el ancho de la cara es mayor a un umbral, asumimos que hay una sonrisa
        return "Feliz"
    else:
        return "Triste"

for (x, y, w, h) in faces:
    emocion = detectar_emocion((x, y, w, h))
    
    cv2.rectangle(imagen, (x, y), (x+w, y+h), (255, 0, 0), 2)
    
    cv2.putText(imagen, emocion, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

cv2.imshow('Deteccion de Emociones', imagen)
cv2.waitKey(0)
cv2.destroyAllWindows()
