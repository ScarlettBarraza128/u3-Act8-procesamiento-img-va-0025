import cv2
import numpy as np
import math

# ==========================================
# PRINT INICIAL
# ==========================================
print("Emily Barraza NC 0025")

# Función para mostrar imágenes ajustadas a un tamaño cómodo en pantalla
def mostrar_imagen(titulo_ventana, imagen, max_ancho=700, max_alto=500):
    alto, ancho = imagen.shape[:2]
    escala = min(max_ancho / ancho, max_alto / alto)
    
    if escala < 1:
        nuevo_ancho = int(ancho * escala)
        nuevo_alto = int(alto * escala)
        imagen_mostrar = cv2.resize(imagen, (nuevo_ancho, nuevo_alto), interpolation=cv2.INTER_AREA)
    else:
        imagen_mostrar = imagen

    cv2.imshow(titulo_ventana, imagen_mostrar)
    cv2.waitKey(0)

# ==========================================
# 1. CARGA DE IMÁGENES Y CANALES RGB/BGR
# ==========================================
ruta_imagen = 'elefante.jpg'
img_color = cv2.imread(ruta_imagen, cv2.IMREAD_COLOR)

if img_color is None:
    raise FileNotFoundError(f"No se pudo cargar '{ruta_imagen}'. Verifica que esté en la misma carpeta.")

# Ejemplo 1: Imagen Original
mostrar_imagen('1. Imagen Original - Emily Barraza NC 0025', img_color)

# Ejemplo 2: Canales Azul, Verde y Rojo a color
b, g, r = cv2.split(img_color)
zeros = np.zeros_like(b)

canal_azul = cv2.merge([b, zeros, zeros])
canal_verde = cv2.merge([zeros, g, zeros])
canal_rojo = cv2.merge([zeros, zeros, r])

tres_canales = np.hstack((canal_azul, canal_verde, canal_rojo))
mostrar_imagen('1b. Canales B, G, R - Emily Barraza NC 0025', tres_canales, max_ancho=900, max_alto=400)

# ==========================================
# 2. VERSIÓN EN ESCALA DE GRISES
# ==========================================
# Ejemplo 3: Escala de grises
img_gray = cv2.imread(ruta_imagen, cv2.IMREAD_GRAYSCALE)
mostrar_imagen('2. Escala de Grises - Emily Barraza NC 0025', img_gray)

# ==========================================
# 3. DETECCIÓN DE ROSTRO Y OJOS (HAAR CASCADES)
# ==========================================
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eyes_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

faces_detected = face_cascade.detectMultiScale(img_gray, scaleFactor=1.1, minNeighbors=5)

if len(faces_detected) > 0:
    (x, y, w, h) = faces_detected[0]
    
    # Ejemplo 4: Solo detección de rostro (cuadro verde)
    img_solo_rostro = img_color.copy()
    cv2.rectangle(img_solo_rostro, (x, y), (x + w, y + h), (0, 255, 0), 2)
    mostrar_imagen('3a. Deteccion de Rostro - Emily Barraza NC 0025', img_solo_rostro)

    # Ejemplo 5: Detección de rostro y ojos (cuadros blancos)
    img_rostro_ojos = img_solo_rostro.copy()
    roi_gray = img_gray[y:y+h, x:x+w]
    eyes = eyes_cascade.detectMultiScale(roi_gray)

    for (ex, ey, ew, eh) in eyes:
        cv2.rectangle(img_rostro_ojos, (x + ex, y + ey), (x + ex + ew, y + ey + eh), (255, 255, 255), 2)

    mostrar_imagen('3b. Deteccion de Rostro y Ojos - Emily Barraza NC 0025', img_rostro_ojos)

    # ==========================================
    # 4. ENDEREZAR LA IMAGEN (ROTACIÓN)
    # ==========================================
    angulo = 0
    if len(eyes) >= 2:
        eyes = sorted(eyes, key=lambda e: e[0])
        ojo_izq_centro = (eyes[0][0] + eyes[0][2] // 2, eyes[0][1] + eyes[0][3] // 2)
        ojo_der_centro = (eyes[1][0] + eyes[1][2] // 2, eyes[1][1] + eyes[1][3] // 2)

        delta_y = ojo_der_centro[1] - ojo_izq_centro[1]
        delta_x = ojo_der_centro[0] - ojo_izq_centro[0]
        angulo = math.degrees(math.atan2(delta_y, delta_x))

    rows, cols = img_color.shape[:2]
    M = cv2.getRotationMatrix2D((cols / 2, rows / 2), angulo, 1)
    img_rotated = cv2.warpAffine(img_color, M, (cols, rows))

    # Ejemplo 6: Comparación lado a lado (Original vs Enderezada)
    comparacion_rotacion = np.hstack((img_color, img_rotated))
    mostrar_imagen(f'4. Original vs Enderezada ({angulo:.1f} grados) - Emily Barraza NC 0025', comparacion_rotacion, max_ancho=900, max_alto=450)

    # ==========================================
    # 5. RECORTE DE LA CARA (CON PADDING)
    # ==========================================
    p = 20
    y1 = max(0, y - p)
    y2 = min(rows, y + h + p)
    x1 = max(0, x - p)
    x2 = min(cols, x + w + p)

    # Ejemplo 7: Visualización del cuadro original y el cuadro con padding
    img_padding_vis = img_rotated.copy()
    cv2.rectangle(img_padding_vis, (x, y), (x + w, y + h), (0, 255, 0), 2)
    cv2.rectangle(img_padding_vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
    mostrar_imagen('5a. Area de Padding - Emily Barraza NC 0025', img_padding_vis)

    # Ejemplo 8: Recorte final
    img_cropped = img_rotated[y1:y2, x1:x2]
    mostrar_imagen('5b. Recorte Guardado (crop_elefante.jpg) - Emily Barraza NC 0025', img_cropped)
    cv2.imwrite('crop_elefante.jpg', img_cropped)

    img_procesar = img_cropped
else:
    print("Aviso: No se detectaron rostros humanos en 'elefante.jpg'. Se continuará con la imagen completa.")
    img_procesar = img_color

# ==========================================
# 6. REDIMENSIONAMIENTO (4 MÉTODOS DE INTERPOLACIÓN)
# ==========================================
# Ejemplo 9: Cuadrícula con Cubic, Lanczos, Linear y Area
nuevo_ancho, nuevo_alto = 224, 224
dim = (nuevo_ancho, nuevo_alto)

res_cubic = cv2.resize(img_procesar, dim, interpolation=cv2.INTER_CUBIC)
res_lanczos = cv2.resize(img_procesar, dim, interpolation=cv2.INTER_LANCZOS4)
res_linear = cv2.resize(img_procesar, dim, interpolation=cv2.INTER_LINEAR)
res_area = cv2.resize(img_procesar, dim, interpolation=cv2.INTER_AREA)

# Agregar etiquetas de texto a cada una
font = cv2.FONT_HERSHEY_SIMPLEX
cv2.putText(res_cubic, 'cubic', (10, 25), font, 0.7, (0, 255, 0), 2)
cv2.putText(res_lanczos, 'lanczos', (10, 25), font, 0.7, (0, 255, 0), 2)
cv2.putText(res_linear, 'linear', (10, 25), font, 0.7, (0, 255, 0), 2)
cv2.putText(res_area, 'area', (10, 25), font, 0.7, (0, 255, 0), 2)

fila_superior = np.hstack((res_cubic, res_lanczos))
fila_inferior = np.hstack((res_linear, res_area))
cuadricula_resize = np.vstack((fila_superior, fila_inferior))

mostrar_imagen('6. Interpolaciones (224x224) - Emily Barraza NC 0025', cuadricula_resize, max_ancho=500, max_alto=500)
img_resized = res_linear

# ==========================================
# 7. NORMALIZACIÓN
# ==========================================
# A) Normalización visual (rango 0 a 255)
norm_img = cv2.normalize(img_resized, None, 0, 255, cv2.NORM_MINMAX)

# Ejemplo 10: Comparación Original (Redimensionada) vs Normalizada
comparacion_norm = np.hstack((img_resized, norm_img))
mostrar_imagen('7. Original vs Normalizada - Emily Barraza NC 0025', comparacion_norm, max_ancho=600, max_alto=350)

# B) Normalización matemática para Red Neuronal (media 0, desviación estándar 1)
img_float = img_resized.astype(np.float32)
img_nn_ready = (img_float - np.mean(img_float)) / np.std(img_float)
print("Forma final lista para la red neuronal:", img_nn_ready.shape)

# Cerrar todas las ventanas al finalizar
cv2.destroyAllWindows()

# ==========================================
# PRINT FINAL
# ==========================================
print("Emily Barraza NC 0025")