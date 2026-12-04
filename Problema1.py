import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Definimos función para mostrar imágenes (la misma vista en clase, Unidad 3)
def imshow(img, new_fig=True, title=None, color_img=False, blocking=False, colorbar=True, ticks=False):
    if new_fig:
        plt.figure()
    if color_img:
        plt.imshow(img)
    else:
        plt.imshow(img, cmap='gray')
    plt.title(title)
    if not ticks:
        plt.xticks([]), plt.yticks([])
    if colorbar:
        plt.colorbar()
    if new_fig:
        plt.show(block=blocking)


#  Parámetros

# Rutas relativas a la carpeta del script (funciona sin importar desde dónde se ejecute)
CARPETA_SCRIPT = os.path.dirname(os.path.abspath(__file__))
RUTA_IMAGEN = os.path.join(CARPETA_SCRIPT, "monedas.jpg")
CARPETA_SALIDAS = os.path.join(CARPETA_SCRIPT, "salidas", "problema1")

CANNY_TH1, CANNY_TH2 = 20, 60          # Umbrales de Canny (bajos: a la derecha el fondo es claro y los bordes son débiles)
K_DILATACION = 21                      # Elemento estructural para cerrar los contornos antes de rellenar
K_APERTURA = 61                        # Apertura final: elimina restos de bordes (la moneda más chica mide ~270 px de diámetro)
FP_UMBRAL = 0.066                      # Factor de forma A/P^2 (U7): círculo 0.0796, cuadrado 0.0625. Medido: monedas 0.068-0.071, dados 0.058-0.063
AREA_10_CENTAVOS = 75000               # Área (pixels) por debajo de la cual la moneda es de 10 centavos
AREA_1_PESO = 97000                    # Área por debajo de la cual es de 1 peso; por encima, de 50 centavos
TH_PUNTOS = 90                         # Los puntos de los dados son casi negros
FP_PUNTO = 0.06                        # Puntos de la cara superior: circulares. Los de las caras laterales se ven achatados
MOSTRAR_FIGURAS = True

COLORES = {"10 centavos": (0, 120, 255), "1 peso": (0, 200, 0), "50 centavos": (255, 0, 0), "Dado": (255, 0, 255)}   # RGB


def mostrar_y_guardar(img, titulo, archivo, color_img=False):
    # Muestra la etapa con imshow y la guarda en la carpeta de salidas
    if MOSTRAR_FIGURAS:
        imshow(img, title=titulo, color_img=color_img, colorbar=False)
    if color_img:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    cv2.imwrite(os.path.join(CARPETA_SALIDAS, archivo), img)


def elemento(k):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def rellenar_huecos(mascara):
    # Relleno de huecos por reconstrucción desde el borde: se inunda el fondo desde la esquina
    # y todo lo que no fue alcanzado (el interior de los contornos cerrados) es objeto.
    fondo = mascara.copy()
    cv2.floodFill(fondo, None, (0, 0), 255)
    return mascara | cv2.bitwise_not(fondo)


def factor_forma(contorno):
    area = cv2.contourArea(contorno)
    perimetro = cv2.arcLength(contorno, True)
    return area / perimetro ** 2


#  A. Segmentación

def segmentar(img_gris):
    # El fondo tiene intensidad no uniforme, así que un umbral global no sirve: trabajamos con bordes.
    img_blur = cv2.GaussianBlur(img_gris, (9, 9), 2)
    bordes = cv2.Canny(img_blur, CANNY_TH1, CANNY_TH2)
    bordes_dil = cv2.dilate(bordes, elemento(K_DILATACION))           # Cierra los huecos de los contornos
    relleno = rellenar_huecos(bordes_dil)
    relleno = cv2.erode(relleno, elemento(K_DILATACION))                # Devuelve los objetos a su tamaño
    mascara = cv2.morphologyEx(relleno, cv2.MORPH_OPEN, elemento(K_APERTURA))
    return img_blur, bordes, bordes_dil, relleno, mascara


#  B. Clasificación de monedas

def clasificar_moneda(area):
    if area < AREA_10_CENTAVOS:
        return "10 centavos"
    if area < AREA_1_PESO:
        return "1 peso"
    return "50 centavos"


#  C. Valor de los dados

def contar_puntos(img_gris, contorno):
    # Umbraliza los pixels oscuros dentro del dado y cuenta las componentes circulares (cara superior).
    x, y, w, h = cv2.boundingRect(contorno)
    mascara = np.zeros(img_gris.shape, np.uint8)
    cv2.drawContours(mascara, [contorno], -1, 255, -1)
    recorte = img_gris[y:y + h, x:x + w]
    puntos_th = np.uint8((recorte < TH_PUNTOS) & (mascara[y:y + h, x:x + w] > 0)) * 255
    contornos, _ = cv2.findContours(puntos_th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    puntos = [c for c in contornos if cv2.contourArea(c) > 100 and factor_forma(c) > FP_PUNTO]
    return puntos, puntos_th, (x, y)


def main():
    os.makedirs(CARPETA_SALIDAS, exist_ok=True)
    img = cv2.imread(RUTA_IMAGEN)
    if img is None:
        raise FileNotFoundError(f"No se encontró la imagen {RUTA_IMAGEN}")
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # --- A. Segmentación ---
    print("=== A. Segmentación ===")
    img_blur, bordes, bordes_dil, relleno, mascara = segmentar(img_gris)
    mostrar_y_guardar(img_rgb, "Imagen original", "a0_original.png", color_img=True)
    mostrar_y_guardar(img_blur, "Escala de grises + filtro gaussiano", "a1_gris_blur.png")
    mostrar_y_guardar(bordes, f"Bordes (Canny {CANNY_TH1}/{CANNY_TH2})", "a2_canny.png")
    mostrar_y_guardar(bordes_dil, f"Dilatación ({K_DILATACION}x{K_DILATACION})", "a3_dilatacion.png")
    mostrar_y_guardar(relleno, "Relleno de huecos + erosión", "a4_relleno.png")
    mostrar_y_guardar(mascara, f"Apertura ({K_APERTURA}x{K_APERTURA}): máscara final", "a5_mascara.png")

    contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contornos = sorted(contornos, key=lambda c: cv2.boundingRect(c)[1])     # De arriba hacia abajo
    print(f"Objetos segmentados: {len(contornos)}")

    monedas, dados = [], []
    img_fp = img_rgb.copy()
    for c in contornos:
        fp = factor_forma(c)
        es_moneda = fp >= FP_UMBRAL
        (monedas if es_moneda else dados).append(c)
        x, y, _, _ = cv2.boundingRect(c)
        color = (0, 200, 0) if es_moneda else (255, 0, 255)
        cv2.drawContours(img_fp, [c], -1, color, 10)
        cv2.putText(img_fp, f"{fp:.3f}", (x, y - 15), cv2.FONT_HERSHEY_SIMPLEX, 2.5, color, 7)
    print(f"Monedas (Fp >= {FP_UMBRAL}): {len(monedas)} | Dados (Fp < {FP_UMBRAL}): {len(dados)}")
    mostrar_y_guardar(img_fp, "Factor de forma: monedas (verde) y dados (violeta)", "a6_factor_forma.png", color_img=True)

    # --- B. Clasificación de monedas ---
    print("\n=== B. Clasificación de monedas ===")
    conteo = {"10 centavos": 0, "1 peso": 0, "50 centavos": 0}
    img_monedas = img_rgb.copy()
    areas = []
    for c in monedas:
        area = cv2.contourArea(c)
        tipo = clasificar_moneda(area)
        conteo[tipo] += 1
        areas.append((area, tipo))
        x, y, _, _ = cv2.boundingRect(c)
        cv2.drawContours(img_monedas, [c], -1, COLORES[tipo], 12)
        cv2.putText(img_monedas, tipo, (x, y - 15), cv2.FONT_HERSHEY_SIMPLEX, 2.5, COLORES[tipo], 7)
    for area, tipo in sorted(areas):
        print(f"  Área = {area:8.0f} px --> {tipo}")
    for tipo, n in conteo.items():
        print(f"Monedas de {tipo}: {n}")
    total = 0.10 * conteo["10 centavos"] + 1.0 * conteo["1 peso"] + 0.50 * conteo["50 centavos"]
    print(f"Total de monedas: {len(monedas)} | Monto total: $ {total:.2f}")

    # Histograma de áreas: muestra los tres grupos y los umbrales elegidos
    fig = plt.figure()
    for tipo in conteo:
        plt.hist([a for a, t in areas if t == tipo], bins=np.arange(50000, 115000, 2000), color=np.array(COLORES[tipo]) / 255, label=tipo)
    plt.axvline(AREA_10_CENTAVOS, color="k", linestyle="--")
    plt.axvline(AREA_1_PESO, color="k", linestyle="--")
    plt.xlabel("Área (pixels)"), plt.ylabel("Cantidad de monedas"), plt.legend(), plt.title("Áreas de las monedas y umbrales")
    fig.savefig(os.path.join(CARPETA_SALIDAS, "b1_histograma_areas.png"))
    if MOSTRAR_FIGURAS:
        plt.show(block=False)
    else:
        plt.close(fig)
    mostrar_y_guardar(img_monedas, "Clasificación de monedas", "b2_monedas.png", color_img=True)

    # --- C. Valor de los dados ---
    print("\n=== C. Valor de los dados ===")
    img_dados = img_rgb.copy()
    img_final = img_monedas.copy()          # El resultado final suma los dados a la imagen de monedas
    valores = []
    for i, c in enumerate(dados, start=1):
        puntos, puntos_th, (x0, y0) = contar_puntos(img_gris, c)
        valores.append(len(puntos))
        print(f"Dado {i}: {len(puntos)}")
        mostrar_y_guardar(puntos_th, f"Dado {i}: pixels oscuros (< {TH_PUNTOS})", f"c{i}_dado_umbral.png")
        x, y, _, _ = cv2.boundingRect(c)
        for im in (img_dados, img_final):
            cv2.drawContours(im, [c], -1, COLORES["Dado"], 12)
            for p in puntos:
                cv2.drawContours(im, [p + (x0, y0)], -1, (0, 255, 255), 8)
            cv2.putText(im, f"Dado {i}: {len(puntos)}", (x, y - 20), cv2.FONT_HERSHEY_SIMPLEX, 3, COLORES["Dado"], 8)
    print(f"Cantidad de dados: {len(dados)} | Suma de los valores: {sum(valores)}")
    mostrar_y_guardar(img_dados, "Valor de los dados (cara superior)", "c3_dados.png", color_img=True)

    # --- Resultado final ---
    resumen = (f"10c: {conteo['10 centavos']}  1$: {conteo['1 peso']}  50c: {conteo['50 centavos']}  "
               f"| Dados: {', '.join(map(str, valores))}")
    cv2.putText(img_final, resumen, (40, img_final.shape[0] - 50), cv2.FONT_HERSHEY_SIMPLEX, 3, (255, 255, 255), 8)
    mostrar_y_guardar(img_final, "Resultado final", "resultado_final.png", color_img=True)

    if MOSTRAR_FIGURAS:
        plt.show()
    else:
        plt.close("all")


if __name__ == "__main__":
    main()
