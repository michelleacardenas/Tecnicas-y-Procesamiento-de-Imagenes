import cv2
import numpy as np
import matplotlib.pyplot as plt

def caricatura(frame):
    borde = cv2.bitwise_not(cv2.Canny(frame, 100, 200))
    grisB = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    grisB = cv2.medianBlur(grisB, 5)
    borde2 = cv2.adaptiveThreshold(grisB, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 7, 7)
    dst = cv2.edgePreservingFilter(frame, flags=2, sigma_s=64, sigma_r=0.25)
    cartoon = cv2.bitwise_and(dst, dst, mask=borde)
    return cartoon

def mostrar_mascara(mascara):
    mascara = mascara.astype(np.uint8)
    mascara_color = cv2.cvtColor(mascara, cv2.COLOR_GRAY2BGR)
    mascara_color[:, :, 1:3] = 0
    return cv2.imshow(f'Imagen Mascara borde canny', mascara_color)

def video_sepia(frame):
    copia = frame.copy()
    copia = cv2.transform(copia, np.matrix([[0.272,0.534,0.131]
                                        ,[0.333,0.286,0.168]
                                        ,[0.393,0.769,0.189]]))
    copia[np.where(copia>255)] = 255
    copia = np.array(copia,dtype=np.uint8)
    return copia

def mostrar_histograma_canny(frame):
    plt.clf()

    if len(frame.shape) == 2:
            hist = cv2.calcHist([frame], [0], None, [256], [0, 256])
            plt.plot(hist, color='k') 

    plt.title("Histograma")
    plt.xlim([0, 256])
    plt.xlabel("Intensidad")
    plt.ylabel("Cantidad de píxeles")
    plt.pause(0.01)

def  mostrar_histograma(frame):
    plt.clf()
    colores = ('b', 'g', 'r')
    for i, color in enumerate(colores):
        hist = cv2.calcHist([frame], [i], None, [256], [0, 256])
        plt.plot(hist, color=color)

    plt.title("Histograma RGB")
    plt.xlim([0, 256])
    plt.xlabel("Intensidad")
    plt.ylabel("Cantidad de píxeles")
    plt.pause(0.01)

def calcular_histograma_bn(imagen):
    hist = cv2.calcHist([imagen], [0], None, [256], [0, 256])
    hist = cv2.normalize(hist, hist, 0, 255, cv2.NORM_MINMAX)
    hist_img = np.zeros((300, 256, 3), dtype=np.uint8)
    for x in range(1, 256):
        cv2.line(hist_img, (x-1, 300 - int(hist[x-1].item())), (x, 300 - int(hist[x].item())), (255, 255, 255), 1)
    return hist_img    


def procesa(frame, num):
    if num == 0: #normal
        mostrar_histograma(frame)
        return cv2.imshow('Imagen Original', frame)
    
    elif num == 1: #espejo
        espejo = cv2.flip(frame, 1)
        mostrar_histograma(espejo)
        return cv2.imshow('Imagen Espejo', espejo)
    
    elif num == 2: #caricatura
        cartoon = caricatura(frame)
        mostrar_histograma(cartoon)
        return cv2.imshow('Caricatura', cartoon) 
    
    elif num == 3: #canal verde
        green = frame.copy()
        green[:, :, [0, 2]] = 0  #elimina canales rojo y azul
        mostrar_histograma(green)
        return cv2.imshow("Imagen en canal verde", green)
    
    elif num == 4: #caricatura + verde
        green = frame.copy()
        green[:, :, [0, 2]] = 0
        combinada = cv2.addWeighted(caricatura(frame), 0.5, green, 0.5, 0)
        mostrar_histograma(combinada)
        return cv2.imshow("Imagen caricatura + verde", combinada)  
    
    elif num == 5: #umbralizacion    #der blanco
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        _, otsu_thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        cv2.imshow("Histograma Otsu", calcular_histograma_bn(otsu_thresh))
        return cv2.imshow("Umbralizacion Otsu", otsu_thresh)

    elif num == 6: #al canal green se le agrega una mascara
        green = frame.copy()
        green[:, :, [0, 2]] = 0
        img_gris = cv2.cvtColor(green, cv2.COLOR_BGR2GRAY)
        mascara_umbral_adaptativo = cv2.adaptiveThreshold(img_gris, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 11, 2)
        green_masked = cv2.bitwise_and(green, green, mask=mascara_umbral_adaptativo) #Aplica la máscara al canal verde
        green_gray = cv2.cvtColor(green_masked, cv2.COLOR_BGR2GRAY)#Convierte la imagen a escala de grises antes de mostrarla
        mostrar_histograma_canny(green_gray)
        return mostrar_mascara(green_gray)

    elif num == 7: #imagen espejo con rojo resaltado
        espejo = cv2.flip(frame, 1)
        hsv= cv2.cvtColor(espejo, cv2.COLOR_BGR2HSV)

        red_bajo2 = np.array([170, 70, 50], np.uint8)
        red_alto2 = np.array([200, 255,255], np.uint8)

        mask_red1 = cv2.inRange(hsv, red_bajo2, red_alto2)
        mask_redBis1 = cv2.bitwise_and(espejo, espejo, mask = mask_red1)

        mostrar_histograma(mask_redBis1)
        return cv2.imshow('Espejo con deteccion de rojo', mask_redBis1)
    
    elif num == 8: #filtro sepia
        sepia = video_sepia(frame)
        mostrar_histograma(sepia)
        return cv2.imshow('Imagen Sepia', sepia)
    
    elif num == 9: #segmentacion grabcut
        mask = np.zeros(frame.shape[:2], np.uint8)
        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        rect = (50, 50, frame.shape[1] - 100, frame.shape[0] - 100)
        cv2.grabCut(frame, mask, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT)
        mask = np.where((mask == 2) | (mask == 0), 0, 1).astype('uint8')
        grabcut_result = frame * mask[:, :, np.newaxis]
        gray_result = cv2.cvtColor(grabcut_result, cv2.COLOR_BGR2GRAY)
        bgr_result = cv2.cvtColor(gray_result, cv2.COLOR_GRAY2BGR)

        if np.count_nonzero(gray_result) > 0:  
            mostrar_histograma(bgr_result)

        return cv2.imshow("Segmentacion GrabCut", grabcut_result)
    
    
def menu():
    print("Menú\n")
    print("0) Video normal")
    print("1) Video modo espejo")
    print("2) Video tipo caricatura")
    print("3) Video en canal green")
    print("4) Video tipo caricatura + canal green")
    print("5) Video con umbralización")
    print("6) Video con máscara en canal green")
    print("7) Video tipo espejo con red")
    print("8) Video con filtro sepia")
    print("9) Video con segmentación grabcut")
    print("q) Salir\n")
    print("Presione 'q' para cerrar las ventanas cuando sean abiertas\n")



#main
try:
    plt.ion()
    menu()
    user_input = input("Ingrese un número del 0 al 9: \n")

    if user_input.lower() == 'q':
        print("Saliendo del programa...")
    else:
        i = int(user_input)
        if 0 <= i <= 9:
            cap = cv2.VideoCapture(0)
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                procesa(frame, i)
                
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

            cap.release()
            cv2.destroyAllWindows()
        else:
            print("Por favor, ingrese un número del 0 al 9.")
except ValueError:
    print("Entrada no válida. Debe ingresar un número del 0 al 9 o 'q' para salir.")