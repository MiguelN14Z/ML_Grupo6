# Predicción de precios de oferta de vivienda — Valle de los Chillos (Grupo 6)

Proyecto final de Machine Learning (USFQ, período 202610). Integrantes: Miguel Nieto, Joel Quijia y Sebastián Cruz.
Estimación del **precio de oferta** de casas y departamentos en venta en el Valle de los Chillos a partir de
anuncios inmobiliarios obtenidos con scraping propio. No es un avalúo profesional.

> ⚠️ Repositorio **privado**. Los datos se usan solo con fines académicos dentro del curso.

- **Informe principal (notebook):** [`notebooks/Proyecto_ML_Grupo6.ipynb`](notebooks/Proyecto_ML_Grupo6.ipynb)
- **Abrir en Google Colab:** https://colab.research.google.com/drive/1RVX-o9I8znlKH8RdGShRPOtEgzm_5LwW?usp=sharing
- Fuentes, criterios, deduplicación y limpieza: [`scraping/fuentes_y_criterios.txt`](scraping/fuentes_y_criterios.txt)
- Diccionario de datos: [`data/diccionario_datos.txt`](data/diccionario_datos.txt)

## Resultados

- Dataset: 927 viviendas únicas (803 casas y 124 departamentos) de Plusvalía; Properati y RE/MAX bloquearon el acceso automatizado y no se evadió el bloqueo.
- Modelos: mediana (referencia), Ridge y Random Forest optimizados con Optuna y RepeatedKFold 5×2, comparados con Wilcoxon; extensión con modelos de comparables.
- Error mediano por vivienda en prueba del modelo final: ≈ 10,5 % en Colab (MAE ≈ USD 30.300, R² ≈ 0,79); con otras versiones de librerías numéricas puede variar unas décimas. Detalle y limitaciones en el notebook.

## Estructura

```
scraping/
  config.py       definición del sector y etiquetas aceptadas por portal
  comun.py        descarga con pausas, detección de bloqueos, limpieza de contactos
  plusvalia.py    listados de Plusvalía
  properati.py    listados de Properati (bloqueado: HTTP 401)
  remax.py        listados de RE/MAX (bloqueado: HTTP 403)
  detalles.py     fichas individuales (antigüedad, coordenadas, características, descripción)
  unir.py         filtros, bitácora, deduplicación y dataset
  limpieza.py     correcciones y exclusiones documentadas (bitácora de limpieza)
  run_all.py      corre todo
  fuentes_y_criterios.txt   portales, fechas, bloqueos, deduplicación y limpieza
notebooks/
  Proyecto_ML_Grupo6.ipynb   informe principal (EDA, modelos, resultados, conclusiones)
data/             dataset procesado, bitácoras y diccionario de datos
```

## Reproducir la extracción

```bash
pip install -r requirements.txt
python -m scraping.run_all              # listados + unir + limpieza
python -m scraping.run_all --detalles   # + fichas individuales (≈ 1 h más, con pausas de 3–6 s)
```

Cada scraper guarda su progreso: si un portal bloquea o se corta la conexión, vuelve a correr el mismo
comando y continúa donde quedó. Si un portal responde con un bloqueo (401, 403, 429, …), el proceso se
detiene: no se evaden bloqueos, autenticación ni CAPTCHA. El código no tiene credenciales.

Archivos incluidos en `data/`:
- `dataset_limpio.csv` — **dataset para el modelo** (927 viviendas)
- `diccionario_datos.txt` — columnas, unidades y definiciones
- `bitacora_filtros.csv` y `bitacora_limpieza.csv` — registros antes y después de cada filtro y paso de limpieza
- `registros_modificados.csv` — cada inmueble corregido o excluido, con el motivo

Al correr el scraping se generan además archivos intermedios que no se incluyen porque se pueden
regenerar: `data/raw/`, `dataset_los_chillos.csv`, `publicaciones.csv` y `resumen_calidad.md`.

## Reproducir el análisis

1. Abrir el notebook en Colab (enlace arriba) y elegir *Entorno de ejecución → Ejecutar todas*.
2. Cuando lo pida, subir `data/dataset_limpio.csv`, `data/bitacora_filtros.csv` y `data/bitacora_limpieza.csv`.
3. La primera celda instala las versiones fijadas (scikit-learn 1.8.0, Optuna 4.8.0, LightGBM 4.6.0,
   CatBoost 1.2.10, XGBoost 3.4.1). Si pide reiniciar la sesión, reiniciar y volver a ejecutar todo.
   La ejecución completa tarda unos 5–10 minutos.

Para correrlo localmente: `pip install -r requirements.txt` y abrir el notebook con los tres CSV en la misma carpeta.

## Uso de IA

Parte del código (scraping y notebook) se desarrolló con ayuda de Claude (Anthropic). Las consultas
realizadas están documentadas como comentarios al inicio de cada archivo de `scraping/` y en las
celdas correspondientes del notebook, según la guía del curso.
