# ---------------------------------------------------------------------------
# Código generado con ayuda de IA (Claude, Anthropic). Consultas realizadas, descritas según la guía del curso:
#   1. Construir el dataset con web scraping propio de anuncios de casas y departamentos en
#      venta.
#   2. Limitar la extracción al Valle de los Chillos (no a todo Quito) y obtener un dataset de
#      tamaño medio a grande combinando varios portales además de Plusvalía (Properati,
#      RE/MAX), respetando robots.txt, con pausas entre peticiones y sin evadir bloqueos.
#   3. Ajustar el scraper a la consigna detallada del grupo 6: campos requeridos, bitácora de
#      filtros, deduplicación entre portales y sin guardar datos personales de los anunciantes.
#   4. Revisar la calidad del dataset e identificar qué registros corregir o excluir (áreas mal
#      cargadas, tipos mal clasificados, anuncios fuera del sector, multiunidad o comerciales,
#      coordenadas genéricas), registrando cada cambio en una bitácora.
# ---------------------------------------------------------------------------
"""
Limpieza del dataset del Valle de los Chillos.

Entrada : data/dataset_los_chillos.csv   (salida de unir.py)
Salidas : data/dataset_limpio.csv        (dataset para el modelo)
          data/bitacora_limpieza.csv     (registros antes/después de cada paso)
          data/registros_modificados.csv (cada exclusión o corrección con su motivo)

Principios:
- Se corrigen errores de captura evidentes y se excluye lo que no pertenece a la
  población de estudio (vivienda individual en venta en Los Chillos).
- NO se eliminan precios altos o bajos solo por ser extremos: sería filtrar con la
  variable objetivo. La única regla sobre el precio es < 10.000 USD (no es un precio
  de venta plausible para una vivienda; suele ser un marcador como "1").
- Las decisiones caso por caso se guardan por id del anuncio en el portal (estable
  entre corridas), no por id_inmueble (que se reasigna en cada corrida de unir.py).
- Ninguna regla aprende de los datos (no hay umbrales por cuantiles): por eso puede
  aplicarse antes de separar entrenamiento y prueba sin fuga de información.

Uso (desde la raíz del repo):  python -m scraping.limpieza
"""

import os
import re

import numpy as np
import pandas as pd

ENTRADA = os.path.join("data", "dataset_los_chillos.csv")
SALIDA = os.path.join("data", "dataset_limpio.csv")

PRECIO_MIN = 10_000          # USD
SUPERFICIE_RURAL = 5_000     # m²: por encima, finca/hacienda/terreno grande (otro mercado)
# Caja geográfica amplia del Valle de los Chillos (grados WGS84). Fuera de ella el pin del mapa no es confiable.
CAJA_LAT = (-0.42, -0.24)
CAJA_LON = (-78.53, -78.33)
LAT_NORTE_QUITO = -0.22      # pines al norte de esta latitud están en Quito urbano, no en Los Chillos
PUNTO_GENERICO_MIN = 5       # misma coordenada exacta en >= 5 anuncios = punto por defecto del portal
AREA_MIN_CONSTRUIDA = 15     # m²: por debajo es un error de captura

# ---------------------------------------------------------------------------
# Revisión manual (id de anuncio en Plusvalía -> motivo). Revisado el 23 y el 30-nov-2026.
# ---------------------------------------------------------------------------
FUERA_DEL_SECTOR = {
    "150712874": "Puengasí (Quito urbano)",
    "151568111": "Edén del Valle – Puengasí (Quito urbano)",
    "151622211": "Alma Lojana – Puengasí (Quito urbano)",
    "151275618": "Nayón (nororiente de Quito)",
    "150080857": "Edificio Aleph, 'norte de Quito' según la descripción",
    "146955374": "barrio La Rumiñahui, Av. del Maestro / 10 de Agosto (norte de Quito)",
}
MULTI_UNIDAD = {  # varias viviendas vendidas juntas o casa rentera: no es una vivienda individual
    "151442934": "casa con 2 departamentos + bodega (arriendos)",
    "149928356": "dos casas con accesos independientes",
    "150655055": "casa rentera",
    "150122334": "propiedad con dos casas",
    "151409235": "casa con 2 departamentos independientes",
    "151587214": "casa rentera",
    "149409043": "incluye 2 casas completas",
    "151184999": "2 casas, 12 dormitorios",
    "150419995": "casa rentera con 2 departamentos",
    "150450978": "casa rentera (Loma de Puengasí)",
    "149509068": "propiedad rentera 3 pisos (Puengasí)",
    "149797696": "casa rentera, 12 dormitorios",
    "150777460": "propiedad multifamiliar",
    "150068705": "casa principal + dos departamentos independientes",
    "149645923": "casa rentera",
    "145842278": "quinta para eventos y rentera",
    "149094082": "3 departamentos independientes",
    "147063028": "casa rentera",
    "150667555": "propiedad rentera",
    "142384564": "casa rentera, comprende 4 casas",
    "151361548": "2 departamentos + 1 mini suite",
    "149182718": "casa rentera / comercial",
    "150659282": "dos casas independientes",
    "147521421": "casa con 2 departamentos independientes",
    "151476679": "casa rentera 3 departamentos",
    "150483744": "casa rentera con 4 departamentos y local",
    "150578445": "dos casas independientes",
    "151342912": "propiedad con dos departamentos",
    "151532253": "casa rentera con dos locales comerciales",
    "149559265": "diseño multifamiliar (2 casas en 1)",
    "146706916": "4 casas independientes en 9 hectáreas",
    "149277504": "edificio de 3 departamentos y una suite",
    "148476459": "tres casas independientes",
    "147178317": "dos casas y un departamento",
    "54332766": "casa-quinta con 2 casas: principal de 632 m² y casa de huéspedes de 144 m²",
}
USO_COMERCIAL = {
    "150460599": "'Propiedad comercial en venta'",
    "147760992": "'propiedad comercial' sobre la Av. General Rumiñahui",
    "144532033": "clínica dental en venta",
    "61840625": "propiedad para clínicas, geriátricos u oficinas",
}
INCONSISTENTES = {
    "149149088": "precio USD 905.000 y 10 dormitorios contradicen la descripción (180 m², 3 dormitorios)",
}
CORRECCIONES = [  # (id_anuncio, campo, valor nuevo, motivo)
    ("149223454", "area_construccion_m2", 133.81, "la descripción dice 133.81 m² de área habitable"),
    ("149008693", "dormitorios", np.nan, "20 dormitorios no es coherente con 325 m²; se deja como faltante"),
    ("151633545", "tipo", "departamento", "categoría casa, pero el anuncio es un departamento de 96 m²"),
    ("148665764", "tipo", "casa", "categoría departamento, pero es una 'casa unifamiliar de tres plantas'"),
    ("90059954", "tipo", "casa", "categoría departamento, pero es una 'quinta de lujo' de 841 m² en 5.000 m² de terreno"),
    ("149741074", "tipo", "casa", "categoría departamento, pero es una casa dentro de un 'conjunto privado de seis casas'"),
    ("147799862", "tipo", "casa", "categoría departamento, pero es una 'quinta tradicional con jardines amplios'"),
    ("151650473", "tipo", "casa", "categoría departamento, pero es una 'amplia y cómoda casa' en Coopedac, Sangolquí"),
]

# Parroquias y sectores conocidos para completar 'parroquia' desde el texto
PARROQUIAS_TEXTO = [
    (r"conocoto|la armenia|monserrat|santa rosa de conocoto", "Conocoto"),
    (r"sangolqu[ií]|inchalillo|cashapamba|capelo|fajardo|san sebasti[aá]n", "Sangolquí"),
    (r"san rafael|el tri[aá]ngulo|san luis shopping|playa chica", "San Rafael"),
    (r"alangas[ií]|el tingo|angamarca", "Alangasí"),
    (r"amagua[ñn]a", "Amaguaña"),
    (r"la merced", "La Merced"),
    (r"guangopolo", "Guangopolo"),
    (r"p[ií]ntag", "Píntag"),
    (r"san pedro de taboada", "San Pedro de Taboada"),
    (r"selva alegre", "Selva Alegre"),
]


class Bitacora:
    def __init__(self):
        self.pasos, self.registros = [], []

    def excluir(self, df, mask, paso, criterio, motivos):
        mask = mask.fillna(False)
        for idx in df.index[mask]:
            self.registros.append(dict(id_inmueble=df.at[idx, "id_inmueble"], id_anuncio=df.at[idx, "id_anuncio"],
                                       accion="excluido", paso=paso, motivo=motivos(df.loc[idx])))
        self.pasos.append(dict(paso=paso, registros_antes=len(df), registros_despues=int((~mask).sum()),
                               afectados=int(mask.sum()), criterio=criterio))
        return df[~mask].copy()

    def corregir(self, df, mask, campo, valor, paso, criterio, motivo):
        mask = mask.fillna(False)
        for idx in df.index[mask]:
            self.registros.append(dict(id_inmueble=df.at[idx, "id_inmueble"], id_anuncio=df.at[idx, "id_anuncio"],
                                       accion=f"corregido: {campo} {df.at[idx, campo]} -> {valor if not callable(valor) else 'regla'}",
                                       paso=paso, motivo=motivo))
        if callable(valor):
            df.loc[mask, campo] = df.loc[mask, campo].map(valor)
        else:
            df.loc[mask, campo] = valor
        self.pasos.append(dict(paso=paso, registros_antes=len(df), registros_despues=len(df),
                               afectados=int(mask.sum()), criterio=criterio))
        return df


def en(df, ids):
    """True si alguna publicación del inmueble tiene un id de anuncio de la lista."""
    ids = set(ids)
    return df["ids_anuncio"].map(lambda xs: bool(ids & set(xs)))


def motivo_de(dic):
    return lambda r: next((dic[i] for i in r["ids_anuncio"] if i in dic), "")


def main():
    df = pd.read_csv(ENTRADA)
    df["ids_anuncio"] = df["urls"].fillna("").map(lambda u: re.findall(r"-(\d+)\.html", u))
    df["id_anuncio"] = df["ids_anuncio"].map(lambda xs: xs[0] if xs else None)
    bit = Bitacora()
    areas = ["area_construccion_m2", "area_total_portal_m2", "area_terreno_m2"]

    # ---------------- Correcciones de captura ----------------
    for c in areas:
        df = bit.corregir(df, df[c] == df["precio_usd"], c, np.nan, f"C1. {c} = precio",
                          "el área es idéntica al precio: se copió el precio en el campo de área",
                          "área igual al precio")
    for c in areas:
        m = (df[c] >= 10_000) & (df["precio_usd"] < 400_000) & ((df[c] / 1000).between(20, 2000))
        df = bit.corregir(df, m, c, lambda v: round(v / 1000, 2), f"C2. {c} escala",
                          "área ≥ 10.000 m² en vivienda < USD 400.000: el decimal se leyó como miles (171.84 -> 171840)",
                          "decimal leído como separador de miles")
    for c in areas:
        df = bit.corregir(df, df[c] < AREA_MIN_CONSTRUIDA, c, np.nan, f"C3. {c} mínima",
                          f"área < {AREA_MIN_CONSTRUIDA} m²: error de captura (p. ej. 1 m²)", "área implausible")
    for ida, campo, valor, motivo in CORRECCIONES:
        df = bit.corregir(df, en(df, [ida]), campo, valor, f"C4. revisión manual ({campo})", motivo, motivo)

    # ---------------- Exclusiones ----------------
    df = bit.excluir(df, df["precio_usd"] < PRECIO_MIN, "E1. precio no plausible",
                     f"precio < USD {PRECIO_MIN:,}".replace(",", "."), lambda r: f"precio USD {r.precio_usd:,.0f}")
    df = bit.excluir(df, en(df, FUERA_DEL_SECTOR), "E2. fuera del sector",
                     "la descripción ubica el inmueble fuera de Los Chillos (revisión manual)", motivo_de(FUERA_DEL_SECTOR))
    texto_lugar = (df["barrio"].fillna("") + " | " + df["descripcion"].fillna("").str[:300]).str.lower()
    menciona_chillos = texto_lugar.str.contains("|".join([rx for rx, _ in PARROQUIAS_TEXTO] + [r"chillos"]), regex=True)
    norte = (df["lat"] > LAT_NORTE_QUITO) & ~menciona_chillos
    df = bit.excluir(df, norte, "E2b. fuera del sector (coordenadas)",
                     f"pin del mapa al norte de lat {LAT_NORTE_QUITO} (Quito urbano) y ni la dirección ni la descripción "
                     "mencionan un lugar de Los Chillos (p. ej. la etiqueta 'Rumiñahui' de Plusvalía incluye el barrio "
                     "La Rumiñahui del norte de Quito)",
                     lambda r: f"lat {r.lat:.3f}, lon {r.lon:.3f}; dirección: {str(r.barrio)[:60]}")
    df = bit.excluir(df, en(df, MULTI_UNIDAD), "E3. multi-unidad",
                     "varias viviendas vendidas juntas o casa rentera (revisión manual de candidatos por palabras clave)",
                     motivo_de(MULTI_UNIDAD))
    df = bit.excluir(df, en(df, USO_COMERCIAL), "E4. uso comercial",
                     "el anuncio ofrece una propiedad comercial, no una vivienda (revisión manual)", motivo_de(USO_COMERCIAL))
    sup = df[["area_total_portal_m2", "area_terreno_m2", "area_terreno_desc_m2"]].max(axis=1)
    df = bit.excluir(df, sup > SUPERFICIE_RURAL, "E5. propiedad rural / terreno grande",
                     f"superficie o terreno > {SUPERFICIE_RURAL:,} m² (finca, hacienda o lote para proyecto)".replace(",", "."),
                     lambda r: "superficie > 5.000 m²")
    df = bit.excluir(df, en(df, INCONSISTENTES), "E6. registro inconsistente",
                     "datos estructurados contradicen la descripción y no se puede saber cuál es correcto",
                     motivo_de(INCONSISTENTES))

    # ---------------- Coordenadas confiables ----------------
    par = df["lat"].round(6).astype(str) + "," + df["lon"].round(6).astype(str)
    generico = df["lat"].notna() & par.map(par.value_counts()).ge(PUNTO_GENERICO_MIN)
    fuera_caja = df["lat"].notna() & ~(df["lat"].between(*CAJA_LAT) & df["lon"].between(*CAJA_LON))
    df["coord_confiable"] = df["lat"].notna() & ~generico & ~fuera_caja
    for m, paso, crit in [(generico, "C5. coordenada genérica",
                           f"la misma coordenada exacta aparece en >= {PUNTO_GENERICO_MIN} anuncios (punto por defecto del portal): se deja como faltante"),
                          (fuera_caja & ~generico, "C6. pin fuera de Los Chillos",
                           "el pin cae fuera de la caja del valle pero el texto ubica la vivienda en Los Chillos: pin mal puesto, se deja como faltante")]:
        for idx in df.index[m]:
            bit.registros.append(dict(id_inmueble=df.at[idx, "id_inmueble"], id_anuncio=df.at[idx, "id_anuncio"],
                                      accion=f"corregido: lat/lon {df.at[idx, 'lat']:.4f},{df.at[idx, 'lon']:.4f} -> nan", paso=paso, motivo=crit))
        bit.pasos.append(dict(paso=paso, registros_antes=len(df), registros_despues=len(df), afectados=int(m.sum()), criterio=crit))
    df.loc[~df["coord_confiable"], ["lat", "lon"]] = np.nan

    # ---------------- Variables derivadas ----------------
    ini = df["descripcion"].fillna("").str[:150].str.lower()
    df["es_suite"] = (df["tipo"] == "departamento") & ini.str.contains(r"\bsuite\b(?!\s*m[aá]ster)", regex=True)

    sin = df["parroquia"].fillna("").str.contains("sin parroquia") | df["parroquia"].isna()
    df["parroquia_origen"] = np.where(sin, "sin dato", "portal")
    texto = (df["barrio"].fillna("") + " | " + df["descripcion"].fillna("").str[:250]).str.lower()
    nuevas = []
    for idx in df.index[sin]:
        encontradas = {p for rx, p in PARROQUIAS_TEXTO if re.search(rx, texto[idx])}
        nuevas.append((idx, encontradas.pop() if len(encontradas) == 1 else None))
    asignadas = 0
    for idx, p in nuevas:
        if p:
            df.at[idx, "parroquia"], df.at[idx, "parroquia_origen"] = p, "texto"
            asignadas += 1
    bit.pasos.append(dict(paso="D1. parroquia desde el texto", registros_antes=len(df), registros_despues=len(df),
                          afectados=asignadas,
                          criterio="si el portal no da parroquia y la dirección o el inicio de la descripción menciona una sola parroquia o sector conocido"))

    df = df.drop(columns=["ids_anuncio"])
    df.to_csv(SALIDA, index=False)
    pd.DataFrame(bit.pasos).to_csv(os.path.join("data", "bitacora_limpieza.csv"), index=False)
    pd.DataFrame(bit.registros).to_csv(os.path.join("data", "registros_modificados.csv"), index=False)

    print(pd.DataFrame(bit.pasos)[["paso", "registros_antes", "registros_despues", "afectados"]].to_string(index=False))
    print(f"\nDataset limpio: {len(df)} inmuebles -> {SALIDA}")
    print(df.groupby("tipo").size().to_string())


if __name__ == "__main__":
    main()
