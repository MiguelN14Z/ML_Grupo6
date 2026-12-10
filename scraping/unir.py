# ---------------------------------------------------------------------------
# Código generado con ayuda de IA (Claude, Anthropic). Consultas realizadas, descritas según la guía del curso:
#   1. Construir el dataset con web scraping propio de anuncios de casas y departamentos en
#      venta.
#   2. Limitar la extracción al Valle de los Chillos (no a todo Quito) y obtener un dataset de
#      tamaño medio a grande combinando varios portales además de Plusvalía (Properati,
#      RE/MAX), respetando robots.txt, con pausas entre peticiones y sin evadir bloqueos.
#   3. Ajustar el scraper a la consigna detallada del grupo 6: campos requeridos, bitácora de
#      filtros, deduplicación entre portales y sin guardar datos personales de los anunciantes.
#   4. Revisar la deduplicación para no unir casas distintas de un mismo conjunto y no perder
#      republicaciones del mismo inmueble.
# ---------------------------------------------------------------------------
"""
Une Plusvalía, Properati y RE/MAX en un solo dataset del Valle de los Chillos.

Pasos (cada uno queda registrado en data/bitacora_filtros.csv con registros antes/después):
  1. Filas leídas por fuente
  2. Duplicados de búsqueda (mismo id visto en dos búsquedas del mismo portal)
  3. Proyectos (anuncios de desarrollos con rango "desde USD ...")
  4. Operación distinta de venta
  5. Tipo de inmueble distinto de casa/departamento (terrenos, locales, suites, ...)
  6. Fuera del sector (definición en config.py)
  7. Sin precio identificable en USD
  8. Mismo inmueble publicado varias veces (en uno o varios portales) -> 1 fila

Regla de duplicado (paso 8): mismo tipo, mismo precio y mismos dormitorios, sin
contradicción en baños o estacionamientos publicados, y además:
  - mismo portal: área igual (±1 % o ±1 m²) y descripción similar (Jaccard de palabras ≥ 0,5),
    porque en Los Chillos hay muchas casas de conjunto con el mismo precio y área;
  - portales distintos: alguna área coincide con ±3 % (cada portal nombra distinto el
    área) o las coordenadas están a menos de 150 m.
Las publicaciones del mismo inmueble comparten id_inmueble (data/publicaciones.csv),
para mantenerlas juntas al separar entrenamiento y prueba.

Faltante vs. cero: un dato que el portal no publica queda vacío (NaN), nunca 0.

Uso (desde la raíz del repo):  python -m scraping.unir
Salidas:
  data/dataset_los_chillos.csv   una fila por inmueble (dataset para el modelo)
  data/publicaciones.csv         una fila por anuncio válido, con su id_inmueble
  data/bitacora_filtros.csv      registros antes/después de cada filtro
  data/resumen_calidad.md        cobertura por fuente y parroquia, % de faltantes
"""

import html
import json
import math
import os
import re
import unicodedata
from collections import Counter

import numpy as np
import pandas as pd

from . import config
from .comun import DATA_RAW, leer_registros, limpiar_contactos

OUT_DIR = "data"
AREA_TOL = 0.03
DIST_MAX_M = 150
PRIORIDAD = {"remax": 0, "properati": 1, "plusvalia": 2}  # para elegir la fila base

# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------
def norm(s):
    if s is None or (isinstance(s, float) and math.isnan(s)):
        return ""
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    return re.sub(r"\s+", " ", s.lower()).strip()


def leer(nombre):
    path = os.path.join(DATA_RAW, f"{nombre}.csv")
    regs = leer_registros(path)
    return pd.DataFrame(regs) if regs else None


# Etiquetas de los portales -> parroquia (o cantón) del Valle de los Chillos
PARROQUIA_CANON = {
    "conocoto": "Conocoto", "la armenia": "Conocoto",
    "alangasi": "Alangasí", "el tingo": "Alangasí",
    "la merced": "La Merced", "amaguana": "Amaguaña", "guangopolo": "Guangopolo",
    "pintag": "Píntag",
    "sangolqui": "Sangolquí", "capelo": "Sangolquí", "fajardo": "Sangolquí",
    "san rafael": "San Rafael", "el triangulo": "San Rafael",
    "san pedro de taboada": "San Pedro de Taboada", "cotogchoa": "Cotogchoa",
    "rumipamba": "Rumipamba (Rumiñahui)",
    "ruminahui": "Rumiñahui (sin parroquia)", "los chillos": "Los Chillos (sin parroquia)",
}


def parroquia_canon(*etiquetas):
    for e in etiquetas:
        n = norm(e).replace("-", " ")
        if n in PARROQUIA_CANON:
            return PARROQUIA_CANON[n]
    for e in etiquetas:  # coincidencia parcial ("Sangolqui Centro", ...)
        n = norm(e).replace("-", " ")
        for k, v in PARROQUIA_CANON.items():
            if k and k in n:
                return v
    return None


PRECIO_RE = re.compile(r"(?:usd|\$|us\$|precio[^.\n]{0,25}?)\s*[\d][\d.,\s]*(?:mil|k)?", re.I)


def quitar_precios(texto):
    """Para usar la descripción como predictor sin fuga: borra montos y menciones de precio."""
    if not isinstance(texto, str):
        return texto
    return PRECIO_RE.sub("[precio]", texto)


PALABRAS = {
    "kw_piscina": r"piscina",
    "kw_jardin": r"jard[ií]n",
    "kw_conjunto_cerrado": r"conjunto (?:cerrado|privado|residencial)|urbanizaci[oó]n (?:cerrada|privada)",
    "kw_seguridad": r"guardian[ií]a|seguridad 24|garita|vigilancia",
    "kw_bbq": r"bbq|barbacoa|parrilla",
    "kw_terraza": r"terraza",
    "kw_estudio": r"estudio",
    "kw_chimenea": r"chimenea",
    "kw_a_estrenar": r"(?:a|por) estrenar",
}


NUM_M2 = r"(\d{1,3}(?:\.\d{3})+(?:,\d{1,2})?|\d+(?:[.,]\s?\d{1,2})?)\s*(?:m2|m²|mts2?|metros)"
CONS_RE = re.compile(r"(?:[aá]rea\s+(?:de\s+)?)?construcci[oó]n\s*(?:de|:|total:?)?\s*" + NUM_M2, re.I)
TERR_RE = re.compile(r"terreno\s*(?:de|:|total:?)?\s*" + NUM_M2 + r"|" + NUM_M2 + r"\s*de\s+terreno", re.I)


def _num(txt):
    t = txt.replace(" ", "")
    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+(?:,\d+)?", t):
        t = t.replace(".", "")
    v = float(t.replace(",", "."))
    return v if 15 <= v <= 100_000 else None


def area_en_texto(texto, rx):
    """Área escrita en la descripción ('área de construcción: 140 m²'); None si no hay."""
    if not isinstance(texto, str):
        return None
    m = rx.search(texto)
    if not m:
        return None
    g = next((x for x in m.groups() if x), None)
    return _num(g) if g else None


# Características estructuradas de la ficha de Plusvalía ('generalFeatures')
CAR_NUMERICAS = {"Número de pisos": "car_numero_pisos", "Niveles construidos": "car_niveles",
                 "Balcón(es)": "car_balcones", "Bodega(s)": "car_bodegas", "Closet": "car_closets"}
CAR_CONTEO = {"car_balcones", "car_bodegas", "car_closets"}   # si la ficha no lo menciona, se asume 0
CAR_EXCLUIR = {"M² de frente", "M² de fondo", "Tipo de precio", "Tipo de Cochera"}


def _slug(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "_", s).strip("_")[:40]


def expandir_caracteristicas(serie, min_frac=0.10):
    """JSON {categoría: ["etiqueta" | "etiqueta=valor"]} -> columnas car_*.
    Binarias (las que aparecen en >= 10 % de las fichas con características): True/False;
    NaN si el anuncio no tiene bloque de características (no se sabe)."""
    filas = []
    for s in serie:
        try:
            c = json.loads(s) if isinstance(s, str) else None
        except Exception:
            c = None
        if not c:
            filas.append(None)
            continue
        d = {}
        for items in c.values():
            for it in items:
                lab, _, v = it.partition("=")
                d[html.unescape(lab).strip()] = v if v else True
        filas.append(d)
    con = [f for f in filas if f is not None]
    if not con:
        return pd.DataFrame(index=serie.index)
    freq = Counter(k for f in con for k in f)
    binarias = sorted(k for k, n in freq.items()
                      if n / len(con) >= min_frac and k not in CAR_EXCLUIR and k not in CAR_NUMERICAS)
    out = {}
    for k in binarias:
        out["car_" + _slug(k)] = [np.nan if f is None else (k in f) for f in filas]
    for k, col in CAR_NUMERICAS.items():
        vals = []
        for f in filas:
            if f is None:
                vals.append(np.nan)
            elif k in f:
                try:
                    v = float(str(f[k]).replace(",", "."))
                except ValueError:
                    v = np.nan
                vals.append(np.nan if v == 0 and col not in CAR_CONTEO else v)
            else:
                vals.append(0.0 if col in CAR_CONTEO else np.nan)
        out[col] = vals
    out["car_precio_negociable"] = [np.nan if f is None or "Tipo de precio" not in f
                                    else str(f["Tipo de precio"]).lower().startswith("negoci") for f in filas]
    return pd.DataFrame(out, index=serie.index)


def flags_texto(texto):
    """True/False si hay texto; NaN si no hay descripción (faltante, no 'no tiene')."""
    if not isinstance(texto, str) or not texto.strip():
        return {k: np.nan for k in PALABRAS}
    t = texto.lower()
    return {k: bool(re.search(p, t)) for k, p in PALABRAS.items()}


def haversine_m(lat1, lon1, lat2, lon2):
    r = 6_371_000
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


# ---------------------------------------------------------------------------
# Bitácora
# ---------------------------------------------------------------------------
class Bitacora:
    def __init__(self):
        self.filas = []

    def paso(self, fuente, paso, antes, despues, criterio):
        self.filas.append(dict(fuente=fuente, paso=paso, registros_antes=antes,
                               registros_despues=despues, eliminados=antes - despues,
                               criterio=criterio))

    def df(self):
        return pd.DataFrame(self.filas)


def aplicar(df, mask_mantener, bit, fuente, paso, criterio):
    antes = len(df)
    out = df[mask_mantener.fillna(False).astype(bool)].copy()
    bit.paso(fuente, paso, antes, len(out), criterio)
    return out


# ---------------------------------------------------------------------------
# Esquema común
# ---------------------------------------------------------------------------
COLS = ["fuente", "id_fuente", "url", "fecha_extraccion", "tipo", "precio_usd",
        "area_construccion_m2", "area_terreno_m2", "area_total_portal_m2",
        "area_sin_definir_m2", "dormitorios", "banos_completos", "medios_banos",
        "estacionamientos", "tiene_estacionamiento", "antiguedad_anios", "planta",
        "parroquia", "barrio", "etiqueta_portal", "lat", "lon", "amenidades",
        "descripcion", "caracteristicas"]


def _merge_detalles(df, fuente):
    det = leer(f"{fuente}_detalles")
    if det is None or not len(det):
        return df, False
    det = det.drop_duplicates(subset="id").copy()
    det["id"] = det["id"].astype(str)
    if fuente == "plusvalia":
        # Anuncios retirados después de la 1.ª descarga (HTTP 410): se usan los datos de esa descarga
        v1p = os.path.join(DATA_RAW, "_anterior", "plusvalia_detalles_v1.csv")
        if os.path.exists(v1p) and "ficha_disponible" in det:
            v1 = pd.read_csv(v1p).drop_duplicates(subset="id")
            v1["id"] = v1["id"].astype(str)
            ok = det["ficha_disponible"].astype(bool)
            repl = v1[v1["id"].isin(det.loc[~ok, "id"])]
            det = pd.concat([det[ok], repl, det[~ok & ~det["id"].isin(repl["id"])]], ignore_index=True)
    df = df.copy()
    df["id"] = df["id"].astype(str)
    return df.merge(det, on="id", how="left", suffixes=("", "_det")), True


def preparar_plusvalia(raw, bit):
    f = "plusvalia"
    bit.paso(f, "1. filas leídas", len(raw), len(raw), "tarjetas leídas en todas las búsquedas")
    df = raw.drop_duplicates(subset="id").copy()
    bit.paso(f, "2. duplicados de búsqueda", len(raw), len(df), "mismo id en dos búsquedas (p. ej. 'los-chillos' y 'conocoto')")
    df = aplicar(df, df["es_proyecto"] != True, bit, f, "3. proyectos", "tarjeta 'posting DEVELOPMENT' (rango de precios)")  # noqa: E712
    bit.paso(f, "4. operación", len(df), len(df), "todas las búsquedas son /venta/")
    df, con_det = _merge_detalles(df, f)
    tipo = df["tipo_busqueda"]
    conflicto = pd.Series(False, index=df.index)
    if con_det and "tipo_ld" in df:
        conflicto = ((tipo == "casa") & (df["tipo_ld"] == "Apartment")) | \
                    ((tipo == "departamento") & (df["tipo_ld"] == "House"))
    df = aplicar(df, tipo.isin(config.TIPOS_VALIDOS) & ~conflicto,
                 bit, f, "5. tipo de inmueble",
                 "categoría de búsqueda casas/departamentos; se excluye si la ficha (JSON-LD) dice otro tipo")
    df = aplicar(df, df["etiqueta_busqueda"].isin(config.PLUSVALIA_ZONAS_INCLUIDAS), bit, f,
                 "6. fuera del sector", "etiqueta de zona en config.PLUSVALIA_ZONAS_INCLUIDAS")
    df = aplicar(df, (df["moneda"] == "USD") & (df["precio"] > 0), bit, f,
                 "7. sin precio USD", "precio publicado en USD (> 0)")

    g = lambda c: df[c] if c in df else pd.Series(np.nan, index=df.index)
    pref = lambda c: g(f"{c}_det").combine_first(g(c)) if f"{c}_det" in df else g(c)
    out = pd.DataFrame({
        "fuente": f, "id_fuente": df["id"].astype(str), "url": df["url"],
        "fecha_extraccion": df["fecha_extraccion"], "tipo": df["tipo_busqueda"],
        "precio_usd": df["precio"],
        "area_construccion_m2": pref("m2_cubiertos"),
        "area_terreno_m2": np.nan,
        "area_total_portal_m2": pref("m2_total"),
        "area_sin_definir_m2": np.nan,
        "dormitorios": pref("habitaciones"),
        "banos_completos": pref("banos"),
        "medios_banos": pref("medios_banos"),
        "estacionamientos": pref("estacionamientos"),
        "tiene_estacionamiento": pref("estacionamientos").map(lambda x: np.nan if pd.isna(x) else x > 0),
        "antiguedad_anios": pref("antiguedad_anios"),
        "planta": np.nan,
        "parroquia": [parroquia_canon(a, b) for a, b in zip(g("parroquia_ld"), df["etiqueta_busqueda"])],
        "barrio": g("calle_ld").where(g("calle_ld").notna(), df.get("direccion")),
        "etiqueta_portal": df["ubicacion"],
        "lat": g("lat"), "lon": g("lon"), "amenidades": np.nan,
        "caracteristicas": g("caracteristicas"),
        "descripcion": g("descripcion").combine_first(df["descripcion_corta"]) if "descripcion" in df else df["descripcion_corta"],
    })
    return out


def preparar_properati(raw, bit):
    f = "properati"
    bit.paso(f, "1. filas leídas", len(raw), len(raw), "tarjetas leídas en todas las búsquedas")
    df = raw.drop_duplicates(subset="id").copy()
    bit.paso(f, "2. duplicados de búsqueda", len(raw), len(df), "mismo id en dos búsquedas")
    df = aplicar(df, df["es_proyecto"] != True, bit, f, "3. proyectos", "tarjeta marcada PROYECTO o 'Desde $'")  # noqa: E712
    df, con_det = _merge_detalles(df, f)
    op_ok = df["operacion"].isna() | df["operacion"].astype(str).str.lower().str.startswith("venta") \
        if "operacion" in df else pd.Series(True, index=df.index)
    df = aplicar(df, op_ok, bit, f, "4. operación", "búsqueda /venta/; se excluye si la ficha dice otra operación")
    tipo_ok = df["tipo_busqueda"].isin(config.TIPOS_VALIDOS)
    if "tipo_vivienda" in df:
        tv = df["tipo_vivienda"].map(norm)
        tipo_ok &= tv.isna() | (tv == "") | tv.isin(["casa", "departamento"])
    df = aplicar(df, tipo_ok, bit, f, "5. tipo de inmueble",
                 "categoría de búsqueda casa/departamento; se excluye si la ficha dice otro tipo (suite, casa de campo, ...)")
    en_sector = df["etiqueta_busqueda"].isin([z for z, _ in config.PROPERATI_BUSQUEDAS])
    df = aplicar(df, en_sector, bit, f, "6. fuera del sector", "búsquedas valle-los-chillos y ruminahui")
    df = aplicar(df, (df["moneda"] == "USD") & (df["precio"] > 0), bit, f,
                 "7. sin precio USD", "precio en USD (> 0)")

    g = lambda c: df[c] if c in df else pd.Series(np.nan, index=df.index)
    banos_t = g("banos_tarjeta")
    out = pd.DataFrame({
        "fuente": f, "id_fuente": df["id"].astype(str), "url": df["url"],
        "fecha_extraccion": df["fecha_extraccion"], "tipo": df["tipo_busqueda"],
        "precio_usd": df["precio"],
        "area_construccion_m2": np.nan, "area_terreno_m2": np.nan, "area_total_portal_m2": np.nan,
        "area_sin_definir_m2": g("m2_ld").combine_first(g("m2_tarjeta")),
        "dormitorios": g("habitaciones"),
        # Tarjeta '2,5 baños' = 2 completos + 1 medio; la ficha da el detalle exacto
        "banos_completos": g("banos").combine_first(np.floor(banos_t)),
        "medios_banos": g("medios_banos").combine_first(banos_t.map(lambda x: 1.0 if pd.notna(x) and x % 1 else np.nan)),
        "estacionamientos": np.nan,
        "tiene_estacionamiento": g("garage_tarjeta").map(lambda x: True if x is True or x == "True" else np.nan),
        "antiguedad_anios": g("antiguedad_anios"),
        "planta": g("planta"),
        "parroquia": [parroquia_canon(p, b) or p for p, b in zip(g("parroquia"), g("barrio"))],
        "barrio": g("barrio"),
        "etiqueta_portal": g("ubicacion"),
        "lat": g("lat"), "lon": g("lon"), "amenidades": g("amenidades"),
        "descripcion": g("descripcion"),
    })
    return out


def preparar_remax(raw, bit):
    f = "remax"
    bit.paso(f, "1. filas leídas", len(raw), len(raw), "anuncios en venta de todo el país")
    df = raw.drop_duplicates(subset="id").copy()
    bit.paso(f, "2. duplicados de búsqueda", len(raw), len(df), "mismo id en dos páginas")
    df = aplicar(df, df["es_proyecto"] != True, bit, f, "3. proyectos", "entrepreneurship = true")  # noqa: E712
    df = aplicar(df, df["operacion"] == "sale", bit, f, "4. operación", "operation = sale")
    df = aplicar(df, df["tipo_portal"].isin(config.TIPOS_VALIDOS), bit, f, "5. tipo de inmueble",
                 "type = casa o departamento (se excluyen terreno, local, oficina, house_comercial, ...)")
    canton = df["canton"].fillna("")
    parroq = df["parroquia"].fillna("")
    en_sector = (df["provincia"] == "Pichincha") & (
        canton.isin(config.REMAX_CANTONES_COMPLETOS) |
        ((canton == "Quito") & parroq.isin(config.REMAX_PARROQUIAS_QUITO)))
    df = aplicar(df, en_sector, bit, f, "6. fuera del sector",
                 "geoLabel en cantón Rumiñahui o en parroquias de Quito de config.REMAX_PARROQUIAS_QUITO")
    df = aplicar(df, (df["moneda"].fillna("USD") == "USD") & (df["precio"] > 0), bit, f,
                 "7. sin precio USD", "currency = USD y precio visible (> 0)")
    out = pd.DataFrame({
        "fuente": f, "id_fuente": df["id"].astype(str), "url": df["url"],
        "fecha_extraccion": df["fecha_extraccion"], "tipo": df["tipo_portal"],
        "precio_usd": df["precio"],
        "area_construccion_m2": df["m2_cubiertos"], "area_terreno_m2": df["m2_terreno"],
        "area_total_portal_m2": df["m2_total"], "area_sin_definir_m2": np.nan,
        "dormitorios": df["habitaciones"], "banos_completos": df["banos"], "medios_banos": np.nan,
        "estacionamientos": np.nan, "tiene_estacionamiento": np.nan,
        "antiguedad_anios": np.nan, "planta": np.nan,
        "parroquia": [parroquia_canon(p, c) or p for p, c in zip(df["parroquia"], df["canton"])],
        "barrio": df["barrio"], "etiqueta_portal": df["ubicacion"],
        "lat": df["lat"], "lon": df["lon"], "amenidades": np.nan, "descripcion": np.nan,
    })
    return out


# ---------------------------------------------------------------------------
# Deduplicación
# ---------------------------------------------------------------------------
AREAS = ["area_construccion_m2", "area_terreno_m2", "area_total_portal_m2", "area_sin_definir_m2"]
JACCARD_MIN = 0.5      # similitud mínima de descripciones (mismo portal)
AREA_TOL_MISMO = 0.01  # ±1 % (o ±1 m²) dentro del mismo portal


def palabras(texto):
    return set(re.findall(r"[a-záéíóúñ]{3,}", texto.lower())) if isinstance(texto, str) else set()


def jaccard(a, b):
    return len(a & b) / len(a | b) if a and b else 0.0


def _difieren(x, y):
    return pd.notna(x) and pd.notna(y) and x != y


def areas_coinciden(va, vb, tol):
    va = [x for x in va if pd.notna(x) and x > 0]
    vb = [x for x in vb if pd.notna(x) and x > 0]
    return any(abs(x - y) <= max(1.0, tol * max(x, y)) for x in va for y in vb)


def mismo_inmueble(a, b):
    """Ya se sabe que coinciden tipo, precio y dormitorios."""
    # Contradicciones explícitas: si el portal publica baños o estacionamientos distintos, son inmuebles distintos
    if _difieren(a["banos"], b["banos"]) or _difieren(a["est"], b["est"]):
        return False
    cerca = all(pd.notna(v) for v in (a["lat"], a["lon"], b["lat"], b["lon"])) and \
        haversine_m(a["lat"], a["lon"], b["lat"], b["lon"]) <= DIST_MAX_M
    if a["fuente"] == b["fuente"]:
        # Mismo portal: en Los Chillos hay muchas casas de conjunto con igual precio y área,
        # así que además se exige una descripción parecida (republicación del mismo anuncio).
        return (areas_coinciden(a["areas"], b["areas"], AREA_TOL_MISMO) or cerca) and \
            jaccard(a["pal"], b["pal"]) >= JACCARD_MIN
    # Portales distintos: cada inmobiliaria redacta su texto; basta área ±3 % o coordenadas cercanas
    return areas_coinciden(a["areas"], b["areas"], AREA_TOL) or cerca


def asignar_inmuebles(pub):
    pub = pub.reset_index(drop=True)
    parent = list(range(len(pub)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    info = [dict(areas=r[AREAS].tolist(), lat=r["lat"], lon=r["lon"], fuente=r["fuente"],
                 banos=r["banos_completos"], est=r["estacionamientos"], pal=palabras(r["descripcion"]))
            for _, r in pub.iterrows()]
    claves = pub[["tipo", "precio_usd", "dormitorios"]]
    ok = claves.notna().all(axis=1)
    for _, idx in claves[ok].groupby(["tipo", "precio_usd", "dormitorios"]).groups.items():
        idx = list(idx)
        for i in range(len(idx)):
            for j in range(i + 1, len(idx)):
                if mismo_inmueble(info[idx[i]], info[idx[j]]):
                    parent[find(idx[i])] = find(idx[j])

    raices = [find(i) for i in range(len(pub))]
    orden = {r: k for k, r in enumerate(dict.fromkeys(raices))}
    pub["id_inmueble"] = [f"CH{orden[r] + 1:05d}" for r in raices]
    return pub


def consolidar(pub):
    pub = pub.copy()
    pub["_prio"] = pub["fuente"].map(PRIORIDAD)
    pub["_completo"] = pub[COLS].notna().sum(axis=1)
    filas = []
    for iid, g in pub.sort_values(["_prio", "_completo"], ascending=[True, False]).groupby("id_inmueble", sort=False):
        base = g.iloc[0].copy()
        for _, otra in g.iloc[1:].iterrows():
            base = base.combine_first(otra)
        base["fuentes"] = "|".join(sorted(set(g["fuente"])))
        base["n_publicaciones"] = len(g)
        base["urls"] = " ".join(g["url"].astype(str))
        base["fecha_extraccion"] = g["fecha_extraccion"].max()
        filas.append(base)
    out = pd.DataFrame(filas).drop(columns=["_prio", "_completo", "fuente", "id_fuente", "url"])
    return out.sort_values("id_inmueble").reset_index(drop=True)


# ---------------------------------------------------------------------------
def resumen_calidad(final, bit_df):
    lineas = ["# Resumen de calidad del dataset — Valle de los Chillos", ""]
    lineas += [f"Inmuebles únicos: **{len(final)}**  ",
               f"Fechas de extracción: {final['fecha_extraccion'].min()} a {final['fecha_extraccion'].max()}", ""]
    lineas += ["## Filtros y deduplicación", "", bit_df.to_markdown(index=False), ""]
    lineas += ["## Cobertura por fuente (inmuebles en los que aparece cada portal)", ""]
    cob = {f: int(final["fuentes"].str.contains(f).sum()) for f in PRIORIDAD}
    lineas += [pd.Series(cob, name="inmuebles").to_frame().to_markdown(), ""]
    lineas += ["## Cobertura por tipo y parroquia", "",
               pd.crosstab(final["parroquia"].fillna("(sin dato)"), final["tipo"], margins=True).to_markdown(), ""]
    falt = (final.isna().mean() * 100).round(1).rename("% faltante").to_frame()
    lineas += ["## Proporción de valores faltantes", "", falt.to_markdown(), ""]
    return "\n".join(lineas)


def main():
    bit = Bitacora()
    partes = []
    for nombre, prep in [("plusvalia", preparar_plusvalia), ("properati", preparar_properati),
                         ("remax", preparar_remax)]:
        raw = leer(nombre)
        if raw is None or not len(raw):
            print(f"  (sin datos de {nombre})")
            continue
        partes.append(prep(raw, bit))
    if not partes:
        print("No hay datos en data/raw/. Corre primero los scrapers.")
        return

    pub = pd.concat(partes, ignore_index=True)[COLS]
    pub["descripcion"] = pub["descripcion"].map(limpiar_contactos)
    pub = asignar_inmuebles(pub)
    final = consolidar(pub)
    bit.paso("todas", "8. mismo inmueble (entre y dentro de portales)", len(pub), len(final),
             f"mismo tipo, precio y dormitorios, sin contradicción en baños/estacionamientos; mismo portal: área ±1 % y "
             f"descripción ≥ {int(JACCARD_MIN * 100)} % similar; portales distintos: área ±{int(AREA_TOL * 100)} % o coordenadas a < {DIST_MAX_M} m")

    # Variables derivadas del texto (sin fuga: se quitan los precios de la descripción)
    final["area_construccion_desc_m2"] = final["descripcion"].map(lambda t: area_en_texto(t, CONS_RE))
    final["area_terreno_desc_m2"] = final["descripcion"].map(lambda t: area_en_texto(t, TERR_RE))
    final["descripcion_sin_precio"] = final["descripcion"].map(quitar_precios)
    texto = final["descripcion_sin_precio"].astype(object).fillna("") + " " + final["amenidades"].astype(object).fillna("")
    flags = pd.DataFrame([flags_texto(t if t.strip() else None) for t in texto], index=final.index)
    final = pd.concat([final, flags], axis=1)
    car = expandir_caracteristicas(final["caracteristicas"])
    final = pd.concat([final, car], axis=1)

    orden = ["id_inmueble", "tipo", "precio_usd", "area_construccion_m2", "area_terreno_m2",
             "area_total_portal_m2", "area_sin_definir_m2", "area_construccion_desc_m2",
             "area_terreno_desc_m2", "dormitorios", "banos_completos",
             "medios_banos", "estacionamientos", "tiene_estacionamiento", "antiguedad_anios",
             "planta", "parroquia", "barrio", "etiqueta_portal", "lat", "lon",
             *PALABRAS.keys(), *car.columns, "caracteristicas", "amenidades", "descripcion", "descripcion_sin_precio",
             "fuentes", "n_publicaciones", "urls", "fecha_extraccion"]
    final = final[orden]

    os.makedirs(OUT_DIR, exist_ok=True)
    final.to_csv(os.path.join(OUT_DIR, "dataset_los_chillos.csv"), index=False)
    pub[["id_inmueble"] + COLS].to_csv(os.path.join(OUT_DIR, "publicaciones.csv"), index=False)
    bit_df = bit.df()
    bit_df.to_csv(os.path.join(OUT_DIR, "bitacora_filtros.csv"), index=False)
    with open(os.path.join(OUT_DIR, "resumen_calidad.md"), "w", encoding="utf-8") as fh:
        fh.write(resumen_calidad(final, bit_df))

    print(bit_df[["fuente", "paso", "registros_antes", "registros_despues", "eliminados"]].to_string(index=False))
    print(f"\nInmuebles únicos: {len(final)}")
    print(final.groupby(["tipo"]).size().to_string())
    print("\nArchivos en data/: dataset_los_chillos.csv, publicaciones.csv, bitacora_filtros.csv, resumen_calidad.md")


if __name__ == "__main__":
    main()
