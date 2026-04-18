import cv2
import pytesseract
import re

pytesseract.pytesseract.tesseract_cmd = r"C:\Users\marip\AppData\Local\Programs\Tesseract-OCR\tesseract.exe"

def ocr_pytesseract(imagen):
    """Extrae texto usando pytesseract."""
    text = pytesseract.image_to_string(imagen, config='--psm 4')
    return text.strip()

def ocr_datos(imagen):
    """Extrae texto usando pytesseract."""
    text = pytesseract.image_to_string(imagen, config='--psm 4')
    lines = text.strip().split("\n")  # Divide el texto en líneas
    return "\n".join(lines[:4])  # 31 líneas

def detectar_texto(imagenDatos, imagenNumeros):
    imagen = cv2.imread(imagenDatos)
    imagen2 = cv2.imread(imagenNumeros)

    gris = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
    gris2 = cv2.cvtColor(imagen2, cv2.COLOR_BGR2GRAY)

    thresh = cv2.threshold(gris, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    thresh2 = cv2.threshold(gris2, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    
    text_pytesseract = ocr_pytesseract(thresh2)
    text_datos = ocr_datos(thresh)
    print(text_datos)

    texto_modificado = re.sub(r'(?<=\d)(?=\d{3})', ' ', text_pytesseract)
    
    numeros_detectados = set(map(int, re.findall(r'\b\d{2,}|\b\d\b(?!\s*\w)', texto_modificado)))  #(?!\s*\w)

    todos_los_numeros = set(range(1, 811))

    numeros_bingo = todos_los_numeros - numeros_detectados
    
    print("Números encontrados en el Bingo: ")
    print(sorted(numeros_bingo))   #321

#detectar_texto(r'C:\Users\marip\OneDrive\Documentos\TMPI\Bingo\imgs\b1d.jpg', r'C:\Users\marip\OneDrive\Documentos\TMPI\Bingo\imgs\b1.jpg')
#detectar_texto(r'C:\Users\marip\OneDrive\Documentos\TMPI\Bingo\imgs\p5d.jpg', r'C:\Users\marip\OneDrive\Documentos\TMPI\Bingo\imgs\p5.jpg')
detectar_texto(r'C:\Users\marip\OneDrive\Documentos\TMPI\Bingo\imgs\p6d.jpeg', r'C:\Users\marip\OneDrive\Documentos\TMPI\Bingo\imgs\p6.jpeg')