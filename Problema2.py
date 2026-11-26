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
RELACION_ASPECTO = (1.0, 3.5)          # Alto/Ancho de un caracter (info_patentes: 1.5-3.0; la "M" y la "W" son más anchas)
ALTO_CARACTER = (8, 35)                # Alto en pixels de un caracter en la imagen original (640x360)
AREA_MINIMA = 15                       # Área mínima de un caracter en la imagen original
CARACTERES = 6                         # Dos grupos de 3 caracteres
ESCALA = 4                             # Ampliación de la placa enderezada
ANCHO_PLACA, ALTO_PLACA = 7.0, 2.4     # Tamaño de la placa medido en alturas de caracter
MEDIA_BANDA = 0.58                     # Media altura de la franja de caracteres (en alturas de caracter)
MOSTRAR_FIGURAS = True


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


#  A. Detección de la placa

def detectar_placa(img_gris):
    th, binaria, stats, centroides, candidatos, grupo = umbral_con_grupo(img_gris, UMBRALES_A, candidatos_caracter)
    if len(grupo) < 3:
        raise ValueError("No se encontró un grupo de caracteres con forma de patente")
    alto = float(np.median(stats[grupo, 3]))

    # La recta que pasa por los centros de los caracteres da la inclinación de la placa
    vx, vy, _, _ = cv2.fitLine(centroides[grupo].astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01).ravel()
    angulo = float(np.degrees(np.arctan2(vy, vx)))
    cx, cy = centroides[grupo].mean(axis=0)

    # Enderezamos (y ampliamos) la imagen alrededor del centro de los caracteres
    M = cv2.getRotationMatrix2D((float(cx), float(cy)), angulo, ESCALA)
    h_img, w_img = img_gris.shape
    rotada = cv2.warpAffine(img_gris, M, (w_img * ESCALA, h_img * ESCALA), flags=cv2.INTER_CUBIC)
    centro = M @ np.array([cx, cy, 1.0])
    H = ESCALA * alto
    pw, ph = ANCHO_PLACA * H, ALTO_PLACA * H
    x0, x1 = int(max(0, centro[0] - pw / 2)), int(centro[0] + pw / 2)
    y0, y1 = int(max(0, centro[1] - 0.55 * ph)), int(centro[1] + 0.45 * ph)
    placa = rotada[y0:y1, x0:x1]

    # Esquinas de la placa en la imagen original (transformación inversa) para dibujarla
    Minv = cv2.invertAffineTransform(M)
    esquinas = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float64)
    esquinas = (Minv[:, :2] @ esquinas.T).T + Minv[:, 2]

    return {"th": th, "binaria": binaria, "stats": stats, "candidatos": candidatos, "grupo": grupo,
            "alto": alto, "angulo": angulo, "rotada": rotada, "centro": centro, "H": H, "x0": x0, "x1": x1,
            "placa": placa, "esquinas": np.int32(np.round(esquinas))}


#  B. Segmentación de caracteres

def segmentar_caracteres(det):
    # Se trabaja sobre una franja horizontal de la placa enderezada, del alto de los caracteres:
    # así quedan afuera el marco blanco y la leyenda "ARGENTINA", que a veces se pegan a los caracteres.
    H, centro = det["H"], det["centro"]
    banda = det["rotada"][int(centro[1] - MEDIA_BANDA * H):int(centro[1] + MEDIA_BANDA * H), det["x0"]:det["x1"]]
    filtro = lambda stats: candidatos_caracter(stats, alto=(0.75 * H, 1.2 * H), area_min=0.08 * H * H,
                                               ancho_total=banda.shape[1])
    umbrales = range(det["th"] - 40, det["th"] + 100, 10)
    th, binaria, stats, _, candidatos, grupo = umbral_con_grupo(banda, umbrales, filtro)
    cajas = [tuple(int(v) for v in stats[k, :4]) for k in grupo]
    return {"banda": banda, "th": th, "binaria": binaria, "stats": stats, "candidatos": candidatos, "cajas": cajas}


#  Visualización

def dibujar_cajas(img, cajas, color, grosor=1):
    salida = img.copy() if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    for x, y, w, h in cajas:
        cv2.rectangle(salida, (x, y), (x + w - 1, y + h - 1), color, grosor)
    return salida


def figura_etapas(id_img, img_rgb, det, seg):
    stats = det["stats"]
    cajas_cand = [stats[k, :4] for k in det["candidatos"]]
    cajas_grupo = [stats[k, :4] for k in det["grupo"]]
    img_placa = img_rgb.copy()
    cv2.polylines(img_placa, [det["esquinas"]], True, (0, 255, 0), 2)
    cajas_seg = seg["cajas"]
    cand_b = [seg["stats"][k, :4] for k in seg["candidatos"]]

    etapas = [
        (img_rgb, "Original"),
        (det["binaria"] * 255, f"A1. Umbral {det['th']}"),
        (dibujar_cajas(det["binaria"] * 255, cajas_cand, (255, 0, 0)), f"A2. Forma de caracter: {len(cajas_cand)}"),
        (dibujar_cajas(img_rgb, cajas_grupo, (255, 0, 0)), f"A3. Grupo de {len(cajas_grupo)} alineados"),
        (img_placa, f"A4. Placa detectada (inclinación {det['angulo']:.1f}°)"),
        (det["placa"], "A5. Placa segmentada y enderezada"),
        (seg["banda"], "B1. Franja de caracteres"),
        (dibujar_cajas(seg["binaria"] * 255, cand_b, (255, 0, 0), 2), f"B2. Umbral {seg['th']} + forma"),
        (dibujar_cajas(seg["banda"], cajas_seg, (255, 0, 0), 2), f"B3. {len(cajas_seg)} caracteres segmentados"),
    ]
    fig = plt.figure(figsize=(15, 8))
    for i, (im, titulo) in enumerate(etapas, start=1):
        plt.subplot(3, 3, i)
        imshow(im, new_fig=False, title=titulo, color_img=(im.ndim == 3), colorbar=False)
    plt.suptitle(f"img{id_img:02d}.png")
    plt.tight_layout()
    fig.savefig(os.path.join(CARPETA_SALIDAS, f"etapas_img{id_img:02d}.png"))
    plt.show(block=False)


def figura_resumen(resultados):
    fig = plt.figure(figsize=(14, 9))
    for i, (id_img, det, seg) in enumerate(resultados, start=1):
        plt.subplot(6, 4, 2 * i - 1)
        imshow(det["placa"], new_fig=False, title=f"img{id_img:02d}: placa", colorbar=False)
        plt.subplot(6, 4, 2 * i)
        imshow(dibujar_cajas(seg["banda"], seg["cajas"], (255, 0, 0), 2), new_fig=False,
               title=f"{len(seg['cajas'])} caracteres", color_img=True, colorbar=False)
    plt.suptitle("Placas detectadas y caracteres segmentados")
    plt.tight_layout()
    fig.savefig(os.path.join(CARPETA_SALIDAS, "resumen.png"))
    plt.show(block=False)


def main():
    os.makedirs(CARPETA_SALIDAS, exist_ok=True)
    resultados = []
    for id_img in IDS_IMAGENES:
        ruta = os.path.join(CARPETA_SCRIPT, f"img{id_img:02d}.png")
        img = cv2.imread(ruta)
        if img is None:
            raise FileNotFoundError(f"No se encontró la imagen {ruta}")
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        det = detectar_placa(img_gris)
        seg = segmentar_caracteres(det)
        print(f"img{id_img:02d}.png | A. Umbral {det['th']:3d}, {len(det['grupo'])} caracteres alineados, "
              f"inclinación {det['angulo']:5.1f}°, placa en {det['esquinas'].tolist()} "
              f"| B. Umbral {seg['th']:3d}, {len(seg['cajas'])} caracteres segmentados")
        figura_etapas(id_img, img_rgb, det, seg)
        resultados.append((id_img, det, seg))

    ok = sum(len(seg["cajas"]) == CARACTERES for _, _, seg in resultados)
    print(f"\nPatentes con los {CARACTERES} caracteres segmentados: {ok} de {len(resultados)}")
    figura_resumen(resultados)
    if MOSTRAR_FIGURAS:
        plt.show()
    else:
        plt.close("all")


if __name__ == "__main__":
    main()
