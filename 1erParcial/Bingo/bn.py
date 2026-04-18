import cv2
import pytesseract
import numpy as np

pytesseract.pytesseract.tesseract_cmd = r"C:\Users\marip\AppData\Local\Programs\Tesseract-OCR\tesseract.exe"

def ocr_pytesseract(imagen):
    """Extrae texto usando pytesseract."""
    text = pytesseract.image_to_string(imagen, config='--psm 4')
    return text.strip()

def detectar_texto_y_colores(imagen_path):
    # Cargar la imagen
    imagen = cv2.imread(imagen_path)
    
    # Convertir a escala de grises para mejor OCR
    gris = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
    
    thresh = cv2.threshold(gris, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]

    # OCR con pytesseract
    text_pytesseract = ocr_pytesseract(thresh)
    print(text_pytesseract)
    

detectar_texto_y_colores(r'C:\Users\marip\OneDrive\Documentos\TMPI\Bingo\imgs\p4d.jpeg')