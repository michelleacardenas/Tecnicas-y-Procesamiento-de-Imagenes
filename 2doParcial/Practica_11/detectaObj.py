import cv2

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

miToyClassif = cv2.CascadeClassifier('cascade.xml')

while True:
    ret, frame = cap.read()

    if ret == False:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    toy = miToyClassif.detectMultiScale(gray, scaleFactor=3.2, minNeighbors=10, minSize=(100,100))

    for (x,y,w,h) in toy:
        cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)
        cv2.putText(frame, 'MyToy', (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2, cv2.LINE_AA)

    cv2.imshow('frame', frame)
    if cv2.waitKey(1)==27:
        break

cap.release()
cv2.destroyAllWindows()        