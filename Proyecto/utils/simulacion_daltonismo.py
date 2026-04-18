import numpy as np

def simular_deuteranopia(imagen):
    """
    Aplica una simulación de deuteranopía (deficiencia en la percepción del verde).
    """
    matriz_deuteranopia = np.array([[0.80, 0.20, 0],
                                    [0.258, 0.742, 0],
                                    [0, 0.142, 0.858]])
    
    imagen_float = imagen.astype(np.float32) / 255.0
    simulada = np.tensordot(imagen_float, matriz_deuteranopia, axes=([2], [0]))
    simulada = np.clip(simulada, 0, 1)
    
    return (simulada * 255).astype(np.uint8)
