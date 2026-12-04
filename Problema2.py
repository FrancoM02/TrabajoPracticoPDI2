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
CARPETA_SALIDAS = os.path.join(CARPETA_SCRIPT, "salidas", "problema2")
IDS_IMAGENES = range(1, 13)            # img01.png ... img12.png

UMBRALES_A = range(80, 220, 10)        # Umbrales que se prueban para encontrar los caracteres en la imagen completa
RELACION_ASPECTO = (1.0, 3.5)          # Alto/Ancho de un caracter (medido en las 12 patentes: 1.4 a 2.3, la "M" es la más ancha)
ALTO_CARACTER = (8, 35)                # Alto en pixels de un caracter en la imagen original (640x360)
AREA_MINIMA = 15                       # Área mínima de un caracter en la imagen original
CARACTERES = 6                         # Dos grupos de 3 caracteres
ESCALA = 4                             # Ampliación de la placa enderezada
ANCHO_REGION, ALTO_REGION = 7.0, 3.0   # Región donde se busca la placa, en alturas de caracter (más grande que la placa)
UMBRALES_CANNY = (20, 40, 60, 80)      # Umbral bajo de Canny para el contorno de la placa (el alto es el triple)
ANCHO_PLACA = (4.2, 6.0)               # Ancho de la placa en alturas de caracter (medido: 4.3 a 5.7)
ALTO_PLACA = (1.6, 2.4)                # Alto de la placa en alturas de caracter (medido: 1.9 a 2.4)
PLACA_ESTIMADA = (4.75, 1.2, 0.95)     # Sin contorno cerrado: ancho, alto por encima y por debajo del centro (promedios medidos)
MEDIA_BANDA = 0.58                     # Media altura de la franja de caracteres (en alturas de caracter)
MARGEN_BANDA = 0.5                     # Margen a cada lado de la placa para la franja (en alturas de caracter)
MOSTRAR_FIGURAS = True


def elemento(k):
    k = int(k) | 1                     # tamaño impar
    return cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))


def rellenar_huecos(mascara):
    # Relleno de huecos (Unidad 6): se inunda el fondo desde la esquina de la imagen con un borde agregado
    fondo = cv2.copyMakeBorder(mascara, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    cv2.floodFill(fondo, None, (0, 0), 255)
    return mascara | cv2.bitwise_not(fondo[1:-1, 1:-1])


#  Búsqueda del grupo de caracteres

def candidatos_caracter(stats, alto=ALTO_CARACTER, area_min=AREA_MINIMA, ancho_total=None):
    # Componentes con forma de caracter: relación de aspecto, alto y área. Si se indica ancho_total,
    # se descartan las que tocan los bordes laterales (restos del marco de la placa).
    candidatos = []
    for k in range(1, len(stats)):
        x, y, w, h, a = stats[k]
        if not (RELACION_ASPECTO[0] <= h / w <= RELACION_ASPECTO[1] and alto[0] <= h <= alto[1] and a >= area_min):
            continue
        if ancho_total is not None and (x == 0 or x + w >= ancho_total):
            continue
        candidatos.append(k)
    return candidatos


def buscar_grupo(stats, centroides, candidatos):
    # Busca el grupo de componentes más parecido a una patente: misma altura, alineadas horizontalmente
    # y cercanas. Si son 6, exige que haya una separación mayor entre el 3er y el 4to (dos grupos de 3).
    mejor = []
    for k in candidatos:
        hk = stats[k, 3]
        grupo = [j for j in candidatos
                 if abs(stats[j, 3] - hk) <= 0.2 * hk + 1
                 and abs(centroides[j, 1] - centroides[k, 1]) <= 0.5 * hk
                 and abs(centroides[j, 0] - centroides[k, 0]) <= 5 * hk]
        grupo = sorted(grupo, key=lambda j: stats[j, 0])
        if len(grupo) == CARACTERES:
            saltos = np.diff(centroides[grupo, 0])
            if saltos[2] < 1.4 * np.median(saltos):
                continue
        if abs(len(grupo) - CARACTERES) < abs(len(mejor) - CARACTERES):
            mejor = grupo
    return mejor


def umbral_con_grupo(img_gris, umbrales, filtro):
    # Prueba umbrales hasta encontrar un grupo de 6 caracteres. Si ninguno llega a 6, se queda con el más cercano.
    mejor = None
    for th in umbrales:
        binaria = np.uint8(img_gris > th)
        _, _, stats, centroides = cv2.connectedComponentsWithStats(binaria, connectivity=8)
        candidatos = filtro(stats)
        grupo = buscar_grupo(stats, centroides, candidatos)
        resultado = (th, binaria, stats, centroides, candidatos, grupo)
        if mejor is None or abs(len(grupo) - CARACTERES) < abs(len(mejor[5]) - CARACTERES):
            mejor = resultado
        if len(grupo) == CARACTERES:
            break
    return mejor


#  A. Detección y segmentación de la placa

def segmentar_placa(region, cx, cy, H):
    # Contorno de la placa dentro de la región: bordes, clausura para cerrar el marco, relleno de huecos y
    # apertura para borrar bordes sueltos. Se acepta la componente que contiene a los caracteres si no toca
    # el borde de la región y su tamaño es el de una placa. Se prueban umbrales de Canny de menor a mayor.
    alto_r, ancho_r = region.shape
    blur = cv2.GaussianBlur(region, (5, 5), 0)
    for th in UMBRALES_CANNY:
        bordes = cv2.Canny(blur, th, 3 * th)
        mascara = cv2.morphologyEx(bordes, cv2.MORPH_CLOSE, elemento(0.15 * H))
        mascara = rellenar_huecos(mascara)
        mascara = cv2.morphologyEx(mascara, cv2.MORPH_OPEN, elemento(0.6 * H))
        _, etiquetas, stats, _ = cv2.connectedComponentsWithStats(mascara, connectivity=4)
        k = etiquetas[cy, cx]
        if k == 0:
            continue
        x, y, w, h = stats[k, :4]
        toca_borde = x == 0 or y == 0 or x + w >= ancho_r or y + h >= alto_r
        if (not toca_borde and ANCHO_PLACA[0] <= w / H <= ANCHO_PLACA[1]
                and ALTO_PLACA[0] <= h / H <= ALTO_PLACA[1]):
            return (x, y, w, h), np.uint8(etiquetas == k) * 255, th
    # No se encontró un contorno cerrado: se estima la placa con las proporciones medidas en las demás imágenes
    w, h = PLACA_ESTIMADA[0] * H, (PLACA_ESTIMADA[1] + PLACA_ESTIMADA[2]) * H
    return (int(cx - w / 2), int(cy - PLACA_ESTIMADA[1] * H), int(w), int(h)), mascara, None


def detectar_placa(img_gris):
    th, binaria, stats, centroides, candidatos, grupo = umbral_con_grupo(img_gris, UMBRALES_A, candidatos_caracter)
    if len(grupo) < 3:
        raise ValueError("No se encontró un grupo de caracteres con forma de patente")
    alto = float(np.median(stats[grupo, 3]))

    # La recta que pasa por los centros de los caracteres (cuadrados mínimos) da la inclinación de la placa
    pendiente, _ = np.polyfit(centroides[grupo, 0], centroides[grupo, 1], 1)
    angulo = float(np.degrees(np.arctan(pendiente)))
    cx, cy = centroides[grupo].mean(axis=0)

    # Enderezamos (y ampliamos) la imagen alrededor del centro de los caracteres
    M = cv2.getRotationMatrix2D((float(cx), float(cy)), angulo, ESCALA)
    h_img, w_img = img_gris.shape
    rotada = cv2.warpAffine(img_gris, M, (w_img * ESCALA, h_img * ESCALA), flags=cv2.INTER_CUBIC)
    centro = M @ np.array([cx, cy, 1.0])
    H = ESCALA * alto

    # Región de búsqueda alrededor de los caracteres y segmentación de la placa dentro de ella
    rx0 = int(max(0, centro[0] - ANCHO_REGION * H / 2))
    ry0 = int(max(0, centro[1] - 0.55 * ALTO_REGION * H))
    region = rotada[ry0:int(centro[1] + 0.45 * ALTO_REGION * H), rx0:int(centro[0] + ANCHO_REGION * H / 2)]
    (x, y, w, h), mascara, th_canny = segmentar_placa(region, int(centro[0] - rx0), int(centro[1] - ry0), H)
    x0, y0 = max(0, rx0 + x), max(0, ry0 + y)
    x1, y1 = rx0 + x + w, ry0 + y + h
    placa = rotada[y0:y1, x0:x1]

    # Esquinas de la placa en la imagen original (transformación inversa) para dibujarla
    Minv = cv2.invertAffineTransform(M)
    esquinas = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float64)
    esquinas = (Minv[:, :2] @ esquinas.T).T + Minv[:, 2]

    return {"th": th, "binaria": binaria, "stats": stats, "candidatos": candidatos, "grupo": grupo,
            "alto": alto, "angulo": angulo, "rotada": rotada, "centro": centro, "H": H,
            "x0": x0, "x1": x1,
            "region": region, "mascara": mascara, "th_canny": th_canny, "placa": placa,
            "esquinas": np.int32(np.round(esquinas))}


#  B. Segmentación de caracteres

def segmentar_caracteres(det):
    # Se trabaja sobre una franja horizontal de la placa enderezada, del alto de los caracteres:
    # así quedan afuera el marco blanco y la leyenda "ARGENTINA", que a veces se pegan a los caracteres.
    H, centro = det["H"], det["centro"]
    # A lo ancho se toma la placa con un margen, para que un caracter pegado al marco no toque el borde de la franja
    bx0, bx1 = int(max(0, det["x0"] - MARGEN_BANDA * H)), int(det["x1"] + MARGEN_BANDA * H)
    banda = det["rotada"][int(max(0, centro[1] - MEDIA_BANDA * H)):int(centro[1] + MEDIA_BANDA * H), bx0:bx1]
    filtro = lambda stats: candidatos_caracter(stats, alto=(0.75 * H, 1.2 * H), area_min=0.08 * H * H,
                                               ancho_total=banda.shape[1])
    umbrales = range(det["th"] - 40, det["th"] + 100, 10)
    th, binaria, stats, _, candidatos, grupo = umbral_con_grupo(banda, umbrales, filtro)
    cajas = [tuple(int(v) for v in stats[k, :4]) for k in grupo]
    caracteres = [binaria[y:y + h, x:x + w] * 255 for x, y, w, h in cajas]
    return {"banda": banda, "th": th, "binaria": binaria, "stats": stats, "candidatos": candidatos,
            "cajas": cajas, "caracteres": caracteres}


#  Visualización

def dibujar_cajas(img, cajas, color, grosor=1):
    salida = img.copy() if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    for x, y, w, h in cajas:
        cv2.rectangle(salida, (x, y), (x + w - 1, y + h - 1), color, grosor)
    return salida


def unir_caracteres(caracteres):
    # Pone los caracteres segmentados uno al lado del otro, con una separación gris
    alto = max(c.shape[0] for c in caracteres)
    piezas = [cv2.copyMakeBorder(c, 0, alto - c.shape[0], 6, 6, cv2.BORDER_CONSTANT, value=128) for c in caracteres]
    return np.hstack(piezas)


def figura_etapas(id_img, img_rgb, det, seg):
    stats = det["stats"]
    cajas_cand = [stats[k, :4] for k in det["candidatos"]]
    cajas_grupo = [stats[k, :4] for k in det["grupo"]]
    img_placa = img_rgb.copy()
    cv2.polylines(img_placa, [det["esquinas"]], True, (0, 255, 0), 2)
    cand_b = [seg["stats"][k, :4] for k in seg["candidatos"]]
    metodo = f"Canny {det['th_canny']}" if det["th_canny"] else "sin contorno: estimada"

    etapas = [
        (img_rgb, "Original"),
        (det["binaria"] * 255, f"A1. Umbral {det['th']}"),
        (dibujar_cajas(det["binaria"] * 255, cajas_cand, (255, 0, 0)), f"A2. Forma de caracter: {len(cajas_cand)}"),
        (dibujar_cajas(img_rgb, cajas_grupo, (255, 0, 0)), f"A3. Grupo de {len(cajas_grupo)} alineados"),
        (det["region"], f"A4. Región enderezada ({det['angulo']:.1f}°)"),
        (det["mascara"], f"A5. Máscara de la placa ({metodo})"),
        (img_placa, "A6. Placa detectada"),
        (det["placa"], "A7. Placa segmentada"),
        (seg["banda"], "B1. Franja de caracteres"),
        (dibujar_cajas(seg["binaria"] * 255, cand_b, (255, 0, 0), 2), f"B2. Umbral {seg['th']} + forma"),
        (dibujar_cajas(seg["banda"], seg["cajas"], (255, 0, 0), 2), f"B3. {len(seg['cajas'])} caracteres segmentados"),
    ]
    if seg["caracteres"]:
        etapas.append((unir_caracteres(seg["caracteres"]), "B4. Caracteres individuales"))
    fig = plt.figure(figsize=(16, 9))
    for i, (im, titulo) in enumerate(etapas, start=1):
        plt.subplot(3, 4, i)
        imshow(im, new_fig=False, title=titulo, color_img=(im.ndim == 3), colorbar=False)
    plt.suptitle(f"img{id_img:02d}.png")
    plt.tight_layout()
    fig.savefig(os.path.join(CARPETA_SALIDAS, f"etapas_img{id_img:02d}.png"))
    if MOSTRAR_FIGURAS:
        plt.show(block=False)
    else:
        plt.close(fig)


def figura_resumen(resultados):
    fig = plt.figure(figsize=(14, 9))
    for i, (id_img, det, seg) in enumerate(resultados, start=1):
        plt.subplot(6, 4, 2 * i - 1)
        imshow(det["placa"], new_fig=False, title=f"img{id_img:02d}: placa", colorbar=False)
        plt.subplot(6, 4, 2 * i)
        imshow(dibujar_cajas(seg["banda"], seg["cajas"], (255, 0, 0), 2), new_fig=False,
               title=f"{len(seg['cajas'])} caracteres", color_img=True, colorbar=False)
    plt.suptitle("Placas segmentadas y caracteres")
    plt.tight_layout()
    fig.savefig(os.path.join(CARPETA_SALIDAS, "resumen.png"))
    if MOSTRAR_FIGURAS:
        plt.show(block=False)
    else:
        plt.close(fig)


def main():
    os.makedirs(CARPETA_SALIDAS, exist_ok=True)
    resultados, fallidas = [], []
    for id_img in IDS_IMAGENES:
        ruta = os.path.join(CARPETA_SCRIPT, f"img{id_img:02d}.png")
        img = cv2.imread(ruta)
        if img is None:
            raise FileNotFoundError(f"No se encontró la imagen {ruta}")
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        try:
            det = detectar_placa(img_gris)
        except ValueError as e:
            print(f"img{id_img:02d}.png | {e}")
            fallidas.append(id_img)
            continue
        seg = segmentar_caracteres(det)
        placa = f"contorno con Canny {det['th_canny']}" if det["th_canny"] else "estimada (sin contorno cerrado)"
        print(f"img{id_img:02d}.png | A. Umbral {det['th']:3d}, {len(det['grupo'])} caracteres alineados, "
              f"inclinación {det['angulo']:5.1f}°, placa {placa}, {det['placa'].shape[1]}x{det['placa'].shape[0]} px "
              f"| B. Umbral {seg['th']:3d}, {len(seg['cajas'])} caracteres segmentados")
        figura_etapas(id_img, img_rgb, det, seg)
        resultados.append((id_img, det, seg))

    contorno = sum(det["th_canny"] is not None for _, det, _ in resultados)
    ok = sum(len(seg["cajas"]) == CARACTERES for _, _, seg in resultados)
    print(f"\nPlacas detectadas: {len(resultados)} de {len(IDS_IMAGENES)} "
          f"({contorno} segmentadas por su contorno, {len(resultados) - contorno} estimadas)")
    print(f"Patentes con los {CARACTERES} caracteres segmentados: {ok} de {len(IDS_IMAGENES)}")
    if fallidas:
        print("Sin placa detectada:", ", ".join(f"img{i:02d}.png" for i in fallidas))
    if resultados:
        figura_resumen(resultados)
    if MOSTRAR_FIGURAS:
        plt.show()
    else:
        plt.close("all")


if __name__ == "__main__":
    main()
