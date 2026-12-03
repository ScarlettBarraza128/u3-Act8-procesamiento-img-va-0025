import cv2
import numpy as np
import math

# ==========================================
# PRINT INICIAL
# ==========================================
print("Emily Barraza NC 0025")

# Función para mostrar la imagen solo con el título de la ventana
def mostrar_imagen(titulo_ventana, imagen):
    cv2.imshow(titulo_ventana, imagen)
    cv2.waitKey(0)

# ==========================================
# 1. CARGA DE IMÁGENES
# ==========================================
ruta_imagen = 'elefante.jpg'

# Cargar a color (formato BGR en OpenCV)
img_color = cv2.imread(ruta_imagen, cv2.IMREAD_COLOR)

# Verificar que la imagen exista antes de continuar
if img_color is None:
    raise FileNotFoundError(f"No se pudo cargar '{ruta_imagen}'. Verifica que esté en la misma carpeta.")

mostrar_imagen('1. Imagen Original (Color) Emily Barraza NC 0025', img_color)

# Aislar canales individuales (Ejemplo: canal verde en índice 1)
canal_verde = img_color[:, :, 1]
mostrar_imagen('1b. Canal Verde aislado Emily Barraza NC 0025', canal_verde)

# ==========================================
# 2. VERSIÓN EN ESCALA DE GRISES
# ==========================================
img_gray = cv2.imread(ruta_imagen, cv2.IMREAD_GRAYSCALE)
mostrar_imagen('2. Escala de Grises Emily Barraza NC 0025', img_gray)

# ==========================================
# 3. DETECCIÓN DE ROSTRO Y OJOS (HAAR CASCADES)
# ==========================================
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eyes_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

faces_detected = face_cascade.detectMultiScale(img_gray, scaleFactor=1.1, minNeighbors=5)
img_detecciones = img_color.copy()

if len(faces_detected) > 0:
    (x, y, w, h) = faces_detected[0]
    cv2.rectangle(img_detecciones, (x, y), (x + w, y + h), (0, 255, 0), 2)

    roi_gray = img_gray[y:y+h, x:x+w]
    eyes = eyes_cascade.detectMultiScale(roi_gray)

    for (ex, ey, ew, eh) in eyes:
        cv2.rectangle(img_detecciones, (x + ex, y + ey), (x + ex + ew, y + ey + eh), (255, 255, 255), 2)

    mostrar_imagen('3. Deteccion de Rostro y Ojos Emily Barraza NC 0025', img_detecciones)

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

    mostrar_imagen(f'4. Imagen Enderezada Emily Barraza NC 0025 ({angulo:.1f} grados)', img_rotated)

    # ==========================================
    # 5. RECORTE DE LA CARA (CON PADDING)
    # ==========================================
    p = 20
    y1 = max(0, y - p)
    y2 = min(rows, y + h + p)
    x1 = max(0, x - p)
    x2 = min(cols, x + w + p)

    img_cropped = img_rotated[y1:y2, x1:x2]
    mostrar_imagen('5. Recorte Guardado Emily Barraza NC 0025 (crop_elefante.jpg)', img_cropped)
    cv2.imwrite('crop_elefante.jpg', img_cropped)

    img_procesar = img_cropped
else:
    print("Aviso: No se detectaron rostros humanos en 'elefante.jpg'. Se continuará con la imagen completa.")
    img_procesar = img_color

# ==========================================
# 6. REDIMENSIONAMIENTO DE IMÁGENES
# ==========================================
nuevo_ancho, nuevo_alto = 224, 224
img_resized = cv2.resize(img_procesar, (nuevo_ancho, nuevo_alto), interpolation=cv2.INTER_LINEAR)

mostrar_imagen('6. Redimensionada (224x224) Emily Barraza NC 0025', img_resized)

# ==========================================
# 7. NORMALIZACIÓN
# ==========================================
# A) Normalización visual (rango 0 a 255)
norm_img = np.zeros((nuevo_alto, nuevo_ancho))
norm_img = cv2.normalize(img_resized, norm_img, 0, 255, cv2.NORM_MINMAX)

mostrar_imagen('7. Normalizada Visualmente Emily Barraza NC 0025', norm_img)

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