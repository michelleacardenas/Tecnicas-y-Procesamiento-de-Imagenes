import os
import cv2
import numpy as np
from PIL import Image
from tensorflow.keras.preprocessing.image import ImageDataGenerator

def normalizar_imagen(ruta_imagen, ancho=256, alto=256):
    """
    Redimensiona la imagen a un tamaño fijo.

    Parámetros:
    ruta_imagen (str): Ruta de la imagen a procesar.
    ancho (int): Ancho deseado.
    alto (int): Alto deseado.

    Retorna:
    imagen_redimensionada (np.array): Imagen con nuevo tamaño.
    """
    imagen = cv2.imread(ruta_imagen)
    imagen_redimensionada = cv2.resize(imagen, (ancho, alto))
    return imagen_redimensionada


""
def mejorar_calidad(imagen):
    """
    Mejora la calidad de la imagen usando CLAHE para aumentar el contraste 
    de manera adaptativa sin saturar la imagen.

    Parámetros:
    imagen (np.array): Imagen original en color BGR.

    Retorna:
    imagen_mejorada (np.array): Imagen con contraste mejorado.
    """
    lab = cv2.cvtColor(imagen, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l2 = clahe.apply(l)

    lab_mejorado = cv2.merge((l2, a, b))
    imagen_mejorada = cv2.cvtColor(lab_mejorado, cv2.COLOR_LAB2BGR)
    return imagen_mejorada

def eliminar_ruido(imagen):
    """
    Aplica un desenfoque gaussiano leve para reducir ruido manteniendo los bordes.

    Parámetros:
    imagen (np.array): Imagen original.

    Retorna:
    imagen_suavizada (np.array): Imagen con menor ruido visible.
    """
    return cv2.GaussianBlur(imagen, (3, 3), 0)


""
def segmentar_por_umbral(imagen, umbral=128):
    """
    Convierte la imagen a binaria para segmentación simple.

    Parámetros:
    imagen (np.array): Imagen en escala de grises.
    umbral (int): Valor de corte para binarizar.

    Retorna:
    imagen_segmentada (np.array): Imagen binarizada.
    """
    gris = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
    _, binaria = cv2.threshold(gris, umbral, 255, cv2.THRESH_BINARY)
    return binaria



""
def aumentar_datos(imagen_np):
    """
    Genera variantes de una imagen utilizando rotación, desplazamiento y zoom.

    Parámetros:
    imagen_np (np.array): Imagen en formato NumPy.

    Retorna:
    Lista de imágenes aumentadas.
    """
    datagen = ImageDataGenerator(
        rotation_range=30,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest'
    )

    imagen_np = imagen_np.reshape((1,) + imagen_np.shape)
    imagenes_aug = [next(datagen.flow(imagen_np))[0].astype('uint8') for _ in range(5)]
    return imagenes_aug



""
def convertir_formato(ruta_imagen, formato='PNG', salida='imagen_convertida.png'):
    """
    Convierte una imagen a otro formato.

    Parámetros:
    ruta_imagen (str): Ruta a la imagen original.
    formato (str): Formato destino ('PNG', 'JPEG', etc.).
    salida (str): Ruta de la imagen convertida.

    Retorna:
    None
    """
    imagen = Image.open(ruta_imagen)
    imagen.save(salida, formato)


carpeta_entrada = './imagenes_originales'
carpeta_salida = './imagenes_procesadas'
os.makedirs(carpeta_salida, exist_ok=True)

for nombre_archivo in os.listdir(carpeta_entrada):
    ruta = os.path.join(carpeta_entrada, nombre_archivo)
    
    # Normalización
    img = normalizar_imagen(ruta)

    # Mejora de calidad
    img_mejorada = mejorar_calidad(img)
    img_mejorada = eliminar_ruido(img_mejorada)

    # Guardar imagen mejorada
    nombre_salida = os.path.join(carpeta_salida, 'mejorada_' + nombre_archivo)
    cv2.imwrite(nombre_salida, img_mejorada)

    # Segmentación (opcional)
    img_segmentada = segmentar_por_umbral(img_mejorada)
    cv2.imwrite(os.path.join(carpeta_salida, 'segmentada_' + nombre_archivo), img_segmentada)

    # Aumento de datos
    imagenes_aumentadas = aumentar_datos(img_mejorada)
    for i, img_aug in enumerate(imagenes_aumentadas):
        cv2.imwrite(os.path.join(carpeta_salida, f'aug_{i}_{nombre_archivo}'), img_aug)

    # Conversión de formato
    convertir_formato(ruta, formato='PNG', salida=os.path.join(carpeta_salida, 'convertida_' + 
                                                               nombre_archivo.split('.')[0] + '.PNG'))

print("Procesamiento completo.")