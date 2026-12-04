# Trabajo Práctico N° 2 - Procesamiento de Imágenes I (2026, 2° semestre)

Tecnicatura Universitaria en Inteligencia Artificial - Facultad de Ciencias Exactas, Ingeniería y Agrimensura - Universidad Nacional de Rosario.

Resolución en Python de los dos problemas del trabajo práctico:

| Problema | Script | Descripción |
|---|---|---|
| 1 | `Problema1.py` | Detección y clasificación de monedas y dados (`monedas.jpg`) |
| 2 | `Problema2.py` | Detección de patentes y segmentación de sus caracteres (`img01.png` a `img12.png`) |

El informe con la descripción de los problemas, las dificultades, las técnicas utilizadas, capturas de los pasos intermedios y las conclusiones está en `informe_TP2.pdf`.

## Contenido del repositorio

```
.
├── Problema1.py
├── Problema2.py
├── README.md
├── informe_TP2.pdf
├── TUIA_PDI_TP2_2026_C2.pdf   (enunciado)
├── monedas.jpg                (entrada del problema 1)
└── img01.png ... img12.png    (entradas del problema 2)
```

Como pide la cátedra, el repositorio contiene solo archivos `.py`, `.pdf`, `.md`, `.jpg` y `.png`. Las imágenes de entrada ya están incluidas. La carpeta `salidas/` la crean los scripts al ejecutarse.

## Requisitos y versiones utilizadas

| Elemento | Versión |
|---|---|
| Python | 3.14.10 (también verificado con 3.13.14) |
| numpy | 2.5.5 |
| opencv-python | 5.1.0.95 |
| matplotlib | 3.11.2 |

Instalación sugerida en un entorno virtual:

```bash
python -m venv .venv
source .venv/bin/activate          # Linux/macOS (en fish: source .venv/bin/activate.fish)
# .venv\Scripts\activate           # Windows
pip install numpy==2.5.5 opencv-python==5.1.0.95 matplotlib==3.11.2
```

## Ejecución

Desde la carpeta del repositorio:

```bash
python Problema1.py
python Problema2.py
```

Las rutas se arman respecto de la carpeta del script, así que se pueden ejecutar desde cualquier directorio. Cada script muestra en pantalla las figuras de cada etapa y termina al cerrarlas. Si se ejecuta en un entorno sin pantalla, se puede definir `MPLBACKEND=Agg` antes de ejecutar (las figuras se guardan igual en `salidas/`).

### Problema1.py

1. **Segmentación (A).** El fondo tiene intensidad no uniforme, por lo que no se usa un umbral global: se detectan bordes con Canny, se dilatan para cerrar los contornos, se rellenan los huecos (inundando el fondo desde una esquina), se erosiona y se aplica una apertura para eliminar restos. Monedas y dados se separan con el factor de forma `Fp = A / P²` (círculo ideal 0.0796, cuadrado 0.0625): `Fp >= 0.066` es moneda.
2. **Clasificación de monedas (B).** Por área, que forma tres grupos bien separados: 10 centavos (< 75000 px), 1 peso (< 97000 px) y 50 centavos.
3. **Valor de los dados (C).** Dentro de cada dado se umbralizan los pixels oscuros y se cuentan las componentes circulares (`Fp > 0.06`). Los puntos de las caras laterales se ven achatados por la perspectiva y quedan descartados.

Resultado sobre `monedas.jpg`: 9 monedas de 10 centavos, 5 de 1 peso y 3 de 50 centavos (17 monedas, $ 7.40); dados con valor 5 y 3.

Salidas en `salidas/problema1/`: una imagen por etapa (`a0_original.png` a `a6_factor_forma.png`, `b1_histograma_areas.png`, `b2_monedas.png`, `c1`/`c2_dado_umbral.png`, `c3_dados.png`) y `resultado_final.png`.

### Problema2.py

1. **Detección y segmentación de la placa (A).** Se prueban umbrales crecientes sobre la imagen en escala de grises y, en cada uno, se buscan componentes conectadas con forma de caracter (relación alto/ancho y tamaño, medidos sobre las 12 patentes). Se elige el grupo de componentes de igual altura, alineadas y cercanas, con 6 elementos separados en dos grupos de 3. La recta de cuadrados mínimos que pasa por sus centros (`np.polyfit`) da la inclinación: se endereza la imagen y se toma una región alrededor de los caracteres. Dentro de esa región se segmenta la placa por su contorno (Canny, clausura, relleno de huecos y apertura) y se acepta la componente que contiene a los caracteres si su tamaño es el de una placa. Si el marco no forma un contorno cerrado, la placa se estima con las proporciones medidas en las demás imágenes.
2. **Segmentación de caracteres (B).** Sobre la placa enderezada se toma una franja horizontal del alto de los caracteres (deja afuera el marco blanco, que a veces se pega a los caracteres) y se vuelve a buscar, con umbrales cercanos, el grupo de 6 caracteres. Cada caracter se recorta por separado.

Resultado: las 12 patentes detectadas (10 placas segmentadas por su contorno y 2 estimadas: `img02` e `img12`) y sus 6 caracteres segmentados. Si en alguna imagen no se encuentra la patente, el script lo informa y sigue con las demás.

Salidas en `salidas/problema2/`: `etapas_img<id>.png` (todas las etapas de cada imagen, incluidos los caracteres individuales) y `resumen.png` (las 12 placas y sus caracteres).

## Parámetros configurables

Al inicio de cada script hay constantes con los umbrales y tamaños usados (en los comentarios están los valores medidos que los justifican), y `MOSTRAR_FIGURAS`: con `False` las figuras no se muestran en pantalla y solo se guardan en `salidas/`.

## Limitaciones conocidas

- Problema 1: los umbrales de área dependen de la resolución de `monedas.jpg`. Con otra distancia de cámara habría que recalcularlos (el histograma de áreas `b1_histograma_areas.png` muestra los tres grupos).
- Problema 1: la segmentación es sensible a los parámetros de Canny y de la dilatación. Funciona con Canny 20/60 y 25/75 y dilataciones de 21 a 31; con umbrales más altos algunos contornos quedan abiertos y con más bajos se unen objetos. El margen del factor de forma entre monedas (0.068) y dados (0.063) también es chico.
- Problema 2: se asume una patente del formato anterior (letras claras sobre fondo oscuro, 3 letras y 3 números). Para la patente del Mercosur (letras oscuras sobre fondo blanco, 7 caracteres) haría falta invertir el umbral y cambiar la cantidad de caracteres.
- Problema 2: solo se corrige la rotación de la placa, no la perspectiva. Cuando el marco no está completo (`img02`, `img12`) la placa se estima por proporciones y el recorte puede no coincidir exactamente con su borde.
