# Predicción del precio de oferta de viviendas en el Valle de los Chillos

**Proyecto final de Machine Learning · Universidad San Francisco de Quito · período 202610**  
**Grupo 6:** Miguel Nieto · Joel Quijia · Sebastián Cruz

[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1RVX-o9I8znlKH8RdGShRPOtEgzm_5LwW?usp=sharing)

> ⚠️ Repositorio **privado**. Los datos provienen de anuncios públicos y se usan solo con fines académicos dentro del curso. El resultado es una estimación del **precio de oferta**, no un avalúo profesional.

---

## Resumen

Construimos un dataset propio de **927 viviendas en venta** (803 casas y 124 departamentos) en el Valle de los Chillos mediante web scraping de Plusvalía, y entrenamos modelos de regresión para estimar su precio de oferta en USD. Comparamos un modelo de referencia que predice la mediana con **Ridge** y **Random Forest**, ambos optimizados con **Optuna** y validación cruzada repetida, y contrastamos estadísticamente las dos técnicas con la prueba de **Wilcoxon**. Como extensión probamos aumento de datos, valoración por comparables y un ensamble de diferencias de precio con corrección por kernel, todo seleccionado solo con validación cruzada.

| Resultado | Valor |
|---|---|
| Error mediano por vivienda (MdAPE), Random Forest en validación | 12,17 % |
| Error mediano por vivienda, ensamble final en validación | 10,80 % |
| **Error mediano por vivienda, ensamble final en prueba (186 viviendas)** | **10,49 %** |
| MAE / RMSE / R² en prueba | USD 30.308 / USD 53.238 / 0,789 |
| Wilcoxon Ridge vs. Random Forest (MAE en 10 folds) | W = 1, p = 0,0039 |

![Resultados principales](figuras/resultados_principales.png)

El informe completo, con todo el código y sus salidas, está en el [notebook de Colab](https://colab.research.google.com/drive/1RVX-o9I8znlKH8RdGShRPOtEgzm_5LwW?usp=sharing) ([copia en el repositorio](notebooks/Proyecto_ML_Grupo6.ipynb)).

## Contenido

1. [Introducción](#1-introducción)
2. [Construcción del dataset](#2-construcción-del-dataset)
3. [Análisis exploratorio](#3-análisis-exploratorio)
4. [Metodología](#4-metodología)
5. [Resultados](#5-resultados)
6. [Limitaciones y sesgos](#6-limitaciones-y-sesgos)
7. [Conclusiones](#7-conclusiones)
8. [Cómo reproducir](#8-cómo-reproducir)
9. [Estructura del repositorio](#9-estructura-del-repositorio)
10. [Uso de inteligencia artificial](#10-uso-de-inteligencia-artificial)
11. [Referencias](#11-referencias)

---

## 1. Introducción

El precio de una vivienda depende de muchos factores a la vez: superficie, número de ambientes, antigüedad, ubicación y amenidades. En el Valle de los Chillos conviven casas grandes en terrenos amplios, conjuntos cerrados y departamentos pequeños, con precios que van de USD 30.000 a casi USD 1 millón, por lo que es difícil estimar el valor de un inmueble mirando una sola variable.

El objetivo del proyecto es **estimar el precio de oferta en USD de cada vivienda** a partir de la información publicada en sus anuncios, con una metodología reproducible y sin fuga de información. El precio anunciado no es necesariamente el precio de cierre, así que los resultados describen el mercado de oferta y no sustituyen un avalúo.

## 2. Construcción del dataset

### 2.1 Fuentes y extracción

El scraping se implementó en Python con Requests y Beautiful Soup (carpeta [`scraping/`](scraping)). Se intentó extraer de tres portales:

| Portal | Resultado |
|---|---|
| **Plusvalía** | Extracción completa: 1.001 tarjetas en 23 búsquedas (14 zonas del valle × casas/departamentos) el 23-nov-2026; fichas individuales (coordenadas, antigüedad, características, descripción) el 2-dic-2026. |
| Properati | Respondió **HTTP 401** al acceso automatizado (23 y 30 de noviembre). No se evadió el bloqueo. |
| RE/MAX | El firewall respondió **HTTP 403** (23 y 30 de noviembre). No se evadió el bloqueo. |

Por eso el dataset proviene de una sola fuente, lo que se discute como sesgo en la sección 6. Las URL de búsqueda, las etiquetas de ubicación aceptadas y los criterios están en [`scraping/fuentes_y_criterios.txt`](scraping/fuentes_y_criterios.txt).

**Extracción responsable:**
- Se respetó `robots.txt` (Plusvalía solo permite hasta la página 5, así que las búsquedas grandes se dividieron por rangos de precio) y se esperaron 3–6 s entre peticiones.
- Ante un bloqueo (401, 403, 429…) el proceso se detiene: no se evaden bloqueos, autenticación ni CAPTCHA.
- No se guardan nombres, teléfonos ni correos de anunciantes; las descripciones se limpian de contactos y firmas.
- No se guardan páginas HTML ni capturas de los anuncios.

### 2.2 Filtros y deduplicación

| Paso | Antes | Después | Criterio |
|---|---:|---:|---|
| Tarjetas leídas | 1.001 | 1.001 | todas las búsquedas |
| Duplicados de búsqueda | 1.001 | 999 | mismo anuncio en dos zonas |
| Proyectos inmobiliarios | 999 | 995 | anuncios de desarrollos con rango de precios |
| Mismo inmueble | 995 | 985 | mismo tipo, precio y dormitorios; misma área (±1 %) y descripción similar (Jaccard ≥ 0,5) |

La deduplicación se afinó después de revisar pares a mano: con solo precio, dormitorios y área se unían casas distintas de un mismo conjunto, algo frecuente en Los Chillos.

### 2.3 Limpieza

Ninguna regla usa el precio para eliminar viviendas (salvo precios no plausibles, menores a USD 10.000), y cada cambio queda registrado en [`data/bitacora_limpieza.csv`](data/bitacora_limpieza.csv) y [`data/registros_modificados.csv`](data/registros_modificados.csv).

| Paso | Regla | Viviendas |
|---|---|---:|
| C1–C4 | Correcciones de área (área = precio, decimal leído como miles, áreas < 15 m²) y revisión manual de tipo y dormitorios | se corrigen |
| E1 | Precio no plausible (< USD 10.000) | 985 → 984 |
| E2 / E2b | Fuera del sector según la descripción o el pin del mapa | 984 → 971 |
| E3 | Varias viviendas vendidas juntas (casa rentera, edificio) | 971 → 937 |
| E4 | Uso comercial | 937 → 933 |
| E5 | Propiedad rural o terreno > 5.000 m² | 933 → **927** |
| C5 / C6 | Coordenadas genéricas del portal o fuera del valle → faltantes | 927 |

### 2.4 Variables

Cada fila es un inmueble único con su precio en USD, superficies (construida, total, de terreno y las escritas en la descripción), dormitorios, baños, estacionamientos, antigüedad, parroquia, barrio, coordenadas, características de la ficha y menciones de amenidades en el texto. Los faltantes se distinguen de los ceros: una celda vacía significa que el portal no publicó el dato. El detalle de cada columna, con unidades y fuente, está en [`data/diccionario_datos.txt`](data/diccionario_datos.txt).

## 3. Análisis exploratorio

El precio mediano es **USD 125.000** y la media **USD 166.601**, con un rango de USD 30.000 a USD 950.000. La distribución es asimétrica a la derecha (asimetría 2,45), y el logaritmo la vuelve casi simétrica (0,72). Por eso los modelos trabajan con el logaritmo del precio, aunque todas las métricas se reportan en USD.

![Distribución del precio](figuras/precio_distribucion.png)

La superficie construida y el área total son las variables más asociadas con el precio (Spearman 0,86 y 0,85). La relación es clara pero con mucha dispersión para un mismo tamaño, lo que justifica un modelo multivariable que incorpore ubicación y características.

![Precio vs. área construida](figuras/precio_vs_area.png)

Conocoto y Sangolquí concentran gran parte de la muestra. Solo 670 de las 927 viviendas tienen coordenadas confiables; el mapa muestra cómo se distribuyen los precios en el valle:

<p align="center"><img src="figuras/mapa_precios.png" width="520" alt="Mapa de precios"></p>

Otros hallazgos del EDA:
- Hay 30 anuncios con área construida mayor que el área total del portal: las definiciones de superficie no siempre coinciden, así que se conservan y se tratan con cautela.
- No se eliminan las viviendas más caras: sería filtrar con la variable objetivo.
- Las amenidades mencionadas en el texto reflejan lo que comunica el anunciante, no una verificación.

## 4. Metodología

```mermaid
flowchart LR
    A[Scraping<br/>Plusvalía] --> B[Filtros y<br/>deduplicación]
    B --> C[Limpieza<br/>927 viviendas]
    C --> D[Partición<br/>737 / 186]
    D --> E[Pipelines sklearn<br/>imputación · escalado · one-hot<br/>SelectPercentile f_regression]
    E --> F[Optuna +<br/>RepeatedKFold 5×2]
    F --> G[Ridge vs. RF<br/>Wilcoxon]
    F --> H[Extensión:<br/>comparables + kernel]
    G --> I[Selección por<br/>validación]
    H --> I
    I --> J[Evaluación única<br/>en prueba]
```

### 4.1 Partición y protocolo

- **Prueba final:** 20 % de las viviendas (semilla 42), estratificada por tipo de inmueble y separada antes de ajustar cualquier transformación. Se apartan 4 registros de entrenamiento que podían ser el mismo inmueble que uno de prueba. Quedan **737 viviendas de entrenamiento y 186 de prueba**.
- **Validación cruzada:** RepeatedKFold de 5 folds × 2 repeticiones (10 particiones), manteniendo juntos los posibles duplicados. La guía del curso recomienda 10×10; usamos 5×2 por costo computacional, como permite la consigna.
- La prueba se usa una sola vez, al final. Como ya se había consultado en una versión anterior del proyecto, su resultado se interpreta como evaluación retrospectiva.

### 4.2 Pipeline

Todo el preprocesamiento vive dentro de pipelines de scikit-learn, así que se ajusta solo con los datos de entrenamiento de cada fold:
- Áreas: logaritmo, imputación por mediana con indicador de faltante y escalado.
- Conteos y antigüedad: imputación por mediana con indicador y escalado.
- Categóricas (tipo, parroquia y otras): imputación por la categoría más frecuente y one-hot; las categorías con menos de 4 casos se agrupan.
- Amenidades y características: variables binarias, con indicador de faltante cuando el anuncio no tiene descripción.
- **Selección de variables tipo filter:** `SelectPercentile(f_regression)`, con el percentil como hiperparámetro.
- Objetivo: `TransformedTargetRegressor` con logaritmo del precio; las predicciones vuelven a USD.

No se usa como predictor el precio ni nada calculado con él (como precio por m²), ni URL, identificadores o texto con montos.

### 4.3 Modelos y optimización

- **Referencia:** predice la mediana del precio de entrenamiento.
- **Ridge:** regresión lineal regularizada sobre el logaritmo del precio.
- **Random Forest:** captura relaciones no lineales e interacciones.

Ambos se optimizaron con **Optuna** (TPE; 16 ensayos para Ridge y 12 para Random Forest), minimizando el MAE de validación en las 10 particiones. Además de los hiperparámetros del modelo, Optuna elige el percentil de variables que conserva el filtro y el bloque de variables: *base* (superficies, conteos, antigüedad, tipo, parroquia y amenidades), *geo* (base + coordenadas) o *físico* (geo + superficies y microzonas extraídas del texto).

| Modelo | Mejores hiperparámetros | MAE validación |
|---|---|---:|
| Ridge | α = 3,70 · percentil 100 · bloque *geo* (variables base + coordenadas) | USD 32.677 |
| Random Forest | 200 árboles · profundidad libre · hoja mínima 2 · max_features 0,49 · percentil 50 · bloque *físico* (base + superficies y microzonas del texto + coordenadas) | USD 30.165 |

![Optimización con Optuna](figuras/optimizacion_optuna.png)

Las curvas de aprendizaje muestran que el error de validación sigue bajando al agregar viviendas, de modo que más datos mejorarían ambos modelos. Random Forest tiene una brecha mayor entre entrenamiento y validación, pero también el menor error de validación.

![Curvas de aprendizaje](figuras/curvas_aprendizaje.png)

### 4.4 Extensión: comparables y diferencias de precio

Para intentar bajar el error probamos, siempre dentro de la validación cruzada:
- aumento de datos (Mixup local entre viviendas similares),
- valoración por **comparables** (precio de las viviendas más parecidas del entrenamiento),
- prototipos y corrección de residuos por grupos de viviendas homogéneas,
- un ensamble de **diferencias de precio** (LightGBM aprende cuánto difiere el precio entre pares de viviendas comparables) con **corrección por kernel**.

El modelo final combina diferencias de precio con los 5 comparables geográficos más cercanos (75 %) y un kernel de corrección (25 %). Se eligió por el menor MdAPE de validación entre todas las alternativas. Las distancias entre viviendas se calculan con sus atributos, nunca con sus precios, y en cada fold solo se leen precios de entrenamiento.

## 5. Resultados

### 5.1 Comparación de modelos

| Modelo | Evaluación | MdAPE | MAPE | MAE (USD) | RMSE (USD) | R² |
|---|---|---:|---:|---:|---:|---:|
| Mediana (referencia) | Validación | 33,80 % | 39,68 % | 74.648 | 125.104 | −0,13 |
| Ridge | Validación | 14,62 % | 18,24 % | 32.677 | 57.418 | 0,76 |
| Random Forest | Validación | 12,17 % | 16,64 % | 30.165 | 54.900 | 0,78 |
| Ensamble final | Validación | 10,80 % | 15,45 % | 28.075 | 55.380 | 0,78 |
| **Ensamble final** | **Prueba** | **10,49 %** | 17,01 % | **30.308** | 53.238 | **0,79** |

**Cómo leer las métricas:**
- **MdAPE:** error porcentual de una vivienda típica. Es el indicador principal porque los precios varían mucho entre viviendas.
- **MAE:** error promedio en dólares.
- **RMSE:** como el MAE, pero penaliza más los errores grandes.
- **R²:** proporción de la variación del precio que explica el modelo.

El error de prueba (10,49 %) es muy parecido al de validación (10,80 %), lo que indica que la selección no se sobreajustó a los folds. El resultado queda cerca, pero no por debajo, de la meta de 10 % por vivienda.

### 5.2 Comparación estadística Ridge vs. Random Forest

Comparamos el MAE de ambos modelos en las mismas 10 particiones con la prueba de Wilcoxon de rangos con signo (bilateral):

| | Valor |
|---|---|
| Folds en que Random Forest tiene menor MAE | 9 de 10 |
| Diferencia media de MAE (Ridge − RF) | USD 2.512 |
| Wilcoxon | W = 1, p = 0,0039 |
| Intervalo del 95 % corregido por dependencia (Nadeau–Bengio) | USD −24 a USD 5.048 |

![Comparación por fold](figuras/wilcoxon_folds.png)

Wilcoxon rechaza la igualdad al 5 % a favor de Random Forest. Sin embargo, los folds repetidos no son independientes: con el intervalo corregido, que incluye cero, la diferencia debe interpretarse como evidencia exploratoria, no como confirmación definitiva.

### 5.3 Predicciones y residuos

![Predicciones y residuos](figuras/predicciones_residuos.png)

Los errores crecen con el precio. En viviendas de más de USD 250.000 (30 en la prueba) el MdAPE sube a 20,50 % y el modelo tiende a **subestimarlas** (residuo medio de USD 76.389): hay pocas viviendas caras para aprender. Las casas tienen un MAE de USD 33.440 y los departamentos de USD 10.139, en parte porque los departamentos son más baratos y homogéneos.

### 5.4 Precio medio por grupos (análisis complementario)

También medimos qué tan bien el modelo estima el **precio medio de grupos** de viviendas similares (mismo tipo, parroquia, rango de área y de antigüedad). El criterio de agrupación se fijó antes de consultar la prueba.

| | Por vivienda | Grupos (todos) | Grupos con ≥ 3 viviendas |
|---|---:|---:|---:|
| Random Forest, validación | 12,17 % | 10,01 % | 7,00 % |
| Ensamble final, validación | 10,80 % | 9,91 % | 6,60 % |
| Ensamble final, prueba | 10,49 % | 7,09 % | 5,88 % (148 viviendas, 80 %) |

El error de grupos es menor porque al promediar se compensan las sobreestimaciones y subestimaciones. La misma reducción aparece con Random Forest (de 12,17 % a 7,00 %), así que se debe al promedio y no al modelo. **Estos valores describen el precio medio de segmentos del mercado y no equivalen a una precisión de 5–6 % para una vivienda individual.**

### 5.5 Visualización con t-SNE

<p align="center"><img src="figuras/tsne.png" width="560" alt="t-SNE"></p>

t-SNE proyecta en 2D las características de las viviendas de entrenamiento, ya preprocesadas. El precio solo se usa para colorear. Se ven zonas donde predominan viviendas baratas o caras, pero con mucha mezcla. Es una visualización exploratoria: no prueba que existan grupos reales ni mide la capacidad predictiva.

### 5.6 Importancia de variables

<p align="center"><img src="figuras/importancia_rf.png" width="560" alt="Importancia por permutación"></p>

Con importancia por permutación en Random Forest, las **superficies** son por mucho lo más importante (permutarlas aumenta el MAE en USD 68.086), seguidas de la distribución y la edad (USD 3.943). En el modelo de diferencias, las mayores ganancias vienen de las diferencias de antigüedad y de superficie entre comparables. La importancia indica utilidad predictiva, no causalidad.

## 6. Limitaciones y sesgos

- **Una sola fuente:** el dataset refleja el inventario y el tipo de anunciante de Plusvalía, porque Properati y RE/MAX bloquearon el acceso.
- **Una sola fecha:** listados del 23 de noviembre y fichas del 2 de diciembre de 2026.
- **Precio de oferta, no de cierre:** el precio anunciado puede diferir del precio final de venta.
- **Muestra pequeña en algunos segmentos:** 124 departamentos, pocas viviendas de más de USD 250.000 y parroquias con menos de diez anuncios.
- **Datos declarados por el anunciante:** superficies con definiciones distintas, amenidades no verificadas y coordenadas solo en el 72 % de las viviendas.
- **Optimismo por selección:** se exploraron muchas configuraciones con los mismos folds, y la prueba ya se había consultado antes.
- **Implementación transductiva:** el modelo de comparables usa matrices de distancia de las 927 viviendas (sin sus precios); para valorar un anuncio nuevo habría que recalcularlas.
- **No generaliza directamente** a otros sectores de Quito.

## 7. Conclusiones

- La superficie es la información más valiosa para estimar el precio, pero no basta: para un mismo tamaño los precios varían mucho según ubicación y características.
- Random Forest supera a Ridge en 9 de 10 folds y reduce el error por vivienda de 14,6 % a 12,2 %. La diferencia es significativa con Wilcoxon, pero el intervalo corregido por dependencia pide cautela.
- Usar comparables (aprender de las diferencias de precio entre viviendas parecidas) reduce el error a **10,8 % en validación y 10,5 % en prueba**, cerca de la meta de 10 %.
- El error del precio medio por grupos (5,9 %) es menor solo porque los errores se compensan al promediar; no es la precisión para una vivienda.
- Para mejorar haría falta más datos, sobre todo viviendas caras y departamentos, de varias fuentes y fechas, y validar con anuncios nuevos.

## 8. Cómo reproducir

### Análisis (Colab)

1. Abrir el [notebook en Colab](https://colab.research.google.com/drive/1RVX-o9I8znlKH8RdGShRPOtEgzm_5LwW?usp=sharing) y elegir *Entorno de ejecución → Ejecutar todas*.
2. Cuando lo pida, subir `data/dataset_limpio.csv`, `data/bitacora_filtros.csv` y `data/bitacora_limpieza.csv`. También se pueden subir antes desde el panel de archivos.
3. La primera celda instala las versiones fijadas (scikit-learn 1.8.0, Optuna 4.8.0, LightGBM 4.6.0, CatBoost 1.2.10, XGBoost 3.4.1). Si pide reiniciar la sesión, reiniciar y volver a ejecutar todo.

La ejecución completa tarda unos 10–12 minutos. Con otras versiones de las librerías numéricas, los resultados del ensamble pueden variar unas décimas.

Para correrlo localmente: `pip install -r requirements.txt` y abrir el notebook con los tres CSV en la misma carpeta.

### Extracción

```bash
pip install -r requirements.txt
python -m scraping.run_all              # listados + unir + limpieza
python -m scraping.run_all --detalles   # + fichas individuales (≈ 1 h, con pausas de 3–6 s)
```

Cada scraper guarda su progreso y se puede retomar si se corta la conexión. El código no tiene credenciales. Al correrlo se generan también archivos intermedios que no se incluyen en el repositorio (`data/raw/`, `dataset_los_chillos.csv`, `publicaciones.csv`, `resumen_calidad.md`).

## 9. Estructura del repositorio

```
ML_Grupo6/
├── README.md                    este informe
├── requirements.txt             dependencias (scraping y análisis)
├── notebooks/
│   └── Proyecto_ML_Grupo6.ipynb informe principal con código y resultados
├── scraping/
│   ├── run_all.py               corre todo el proceso
│   ├── plusvalia.py             listados de Plusvalía
│   ├── properati.py, remax.py   listados de Properati y RE/MAX (bloqueados)
│   ├── detalles.py              fichas individuales
│   ├── unir.py                  filtros, deduplicación y bitácora
│   ├── limpieza.py              correcciones y exclusiones documentadas
│   ├── comun.py, config.py      descarga con pausas, sector y etiquetas
│   └── fuentes_y_criterios.txt  portales, fechas, bloqueos, deduplicación y limpieza
├── data/
│   ├── dataset_limpio.csv       dataset para el modelo (927 viviendas)
│   ├── diccionario_datos.txt    columnas, unidades y definiciones
│   ├── bitacora_filtros.csv     registros antes y después de cada filtro
│   ├── bitacora_limpieza.csv    registros antes y después de cada paso de limpieza
│   └── registros_modificados.csv cada vivienda corregida o excluida, con su motivo
└── figuras/                     gráficos usados en este README
```

## 10. Uso de inteligencia artificial

Parte del código (scraping, limpieza y modelado) se desarrolló con ayuda de Claude (Anthropic). Las consultas realizadas están documentadas como comentarios al inicio de cada archivo de `scraping/` y en las celdas correspondientes del notebook, según la guía del curso. Todas las decisiones, resultados e interpretaciones fueron revisados por el grupo.

## 11. Referencias

[1] F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," *Journal of Machine Learning Research*, vol. 12, pp. 2825–2830, 2011.

[2] T. Akiba, S. Sano, T. Yanase, T. Ohta y M. Koyama, "Optuna: A Next-generation Hyperparameter Optimization Framework," en *Proc. ACM SIGKDD*, 2019, pp. 2623–2631.

[3] L. Breiman, "Random Forests," *Machine Learning*, vol. 45, pp. 5–32, 2001.

[4] L. Prokhorenkova et al., "CatBoost: unbiased boosting with categorical features," en *Advances in Neural Information Processing Systems*, 2018.

[5] H. Zhang, M. Cisse, Y. N. Dauphin y D. Lopez-Paz, "mixup: Beyond Empirical Risk Minimization," en *International Conference on Learning Representations*, 2018.

[6] Scikit-learn developers, "Cross-validation: evaluating estimator performance," documentación. [En línea]. Disponible: https://scikit-learn.org/stable/modules/cross_validation.html

[7] Plusvalía, anuncios inmobiliarios de Los Chillos, extracción del 23 de noviembre de 2026. [En línea]. Disponible: https://www.plusvalia.com/

[8] G. Ke et al., "LightGBM: A Highly Efficient Gradient Boosting Decision Tree," en *Advances in Neural Information Processing Systems*, vol. 30, 2017.

[9] B. Schölkopf y A. J. Smola, *Learning with Kernels*. Cambridge, MA: MIT Press, 2002.

[10] F. Wilcoxon, "Individual comparisons by ranking methods," *Biometrics Bulletin*, vol. 1, no. 6, pp. 80–83, 1945.

[11] C. Nadeau y Y. Bengio, "Inference for the generalization error," *Machine Learning*, vol. 52, pp. 239–281, 2003.

[12] L. van der Maaten y G. Hinton, "Visualizing data using t-SNE," *Journal of Machine Learning Research*, vol. 9, pp. 2579–2605, 2008.

[13] Scikit-learn developers, "Permutation feature importance," documentación. [En línea]. Disponible: https://scikit-learn.org/stable/modules/permutation_importance.html

[14] T. Chen y C. Guestrin, "XGBoost: A scalable tree boosting system," en *Proc. ACM SIGKDD*, 2016, pp. 785–794.

[15] P. Geurts, D. Ernst y L. Wehenkel, "Extremely randomized trees," *Machine Learning*, vol. 63, pp. 3–42, 2006.

[16] Scikit-learn developers, "Pipelines and composite estimators," documentación. [En línea]. Disponible: https://scikit-learn.org/stable/modules/compose.html

[17] W. McKinney, "Data structures for statistical computing in Python," en *Proc. 9th Python in Science Conference*, 2010, pp. 56–61.

[18] K. Reitz, "Requests: HTTP for Humans," documentación. [En línea]. Disponible: https://requests.readthedocs.io

[19] L. Richardson, "Beautiful Soup," documentación. [En línea]. Disponible: https://www.crummy.com/software/BeautifulSoup/bs4/doc/

[20] C. R. Harris et al., "Array programming with NumPy," *Nature*, vol. 585, pp. 357–362, 2020.

[21] P. Virtanen et al., "SciPy 1.0: fundamental algorithms for scientific computing in Python," *Nature Methods*, vol. 17, pp. 261–272, 2020.

[22] J. D. Hunter, "Matplotlib: A 2D graphics environment," *Computing in Science & Engineering*, vol. 9, no. 3, pp. 90–95, 2007.

[23] Anthropic, "Claude," asistente de inteligencia artificial, 2026. [En línea]. Disponible: https://claude.ai
