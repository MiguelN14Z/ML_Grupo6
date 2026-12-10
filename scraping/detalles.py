# ---------------------------------------------------------------------------
# Código generado con ayuda de IA (Claude, Anthropic). Consultas realizadas, descritas según la guía del curso:
#   1. Construir el dataset con web scraping propio de anuncios de casas y departamentos en
#      venta.
#   2. Limitar la extracción al Valle de los Chillos (no a todo Quito) y obtener un dataset de
#      tamaño medio a grande combinando varios portales además de Plusvalía (Properati,
#      RE/MAX), respetando robots.txt, con pausas entre peticiones y sin evadir bloqueos.
#   3. Ajustar el scraper a la consigna detallada del grupo 6: campos requeridos, bitácora de
#      filtros, deduplicación entre portales y sin guardar datos personales de los anunciantes.
#   4. Descargar la ficha de cada anuncio para obtener coordenadas, antigüedad, características
#      y descripción, de forma reanudable y deteniéndose ante bloqueos.
# ---------------------------------------------------------------------------
"""
Descarga la ficha individual de cada anuncio válido (Plusvalía y Properati) para
obtener lo que no aparece en el listado:

  Plusvalía : antigüedad, m² totales/cubiertos, baños, medios baños, estacionamientos,
              barrio/parroquia (dirección del JSON-LD), descripción completa.
  Properati : coordenadas (lat/lon), tipo de vivienda, planta, baños y medios baños,
              área, amenidades, antigüedad (si se publica), descripción completa.

Solo se piden fichas de anuncios que pasan los filtros básicos (no proyecto, con precio).
No se guardan teléfonos, correos ni nombres de anunciantes (el JSON-LD de Plusvalía
trae un teléfono: se descarta). Las descripciones se limpian con limpiar_contactos().

Es lento a propósito (3–6 s por ficha): ~1.700 fichas ≈ 2 horas. Guarda progreso;
se puede cortar y volver a correr.

Uso:  python -m scraping.detalles            (ambos portales)
      python -m scraping.detalles plusvalia  (solo uno)
Salida: data/raw/plusvalia_detalles.csv, data/raw/properati_detalles.csv
"""

import base64
import json
import os
import re
import sys

import pandas as pd
from bs4 import BeautifulSoup

from .comun import (leer_registros, DATA_RAW, BlockedError, ensure_dirs, fetch_text, first_float,
                    hoy, limpiar_contactos, parse_antiguedad, to_int)
from .plusvalia import parse_features as pv_parse_features


def _jsonld(soup):
    out = []
    for s in soup.find_all("script", type="application/ld+json"):
        try:
            out.append(json.loads(s.string or s.get_text()))
        except Exception:
            pass
    return out


def _walk(o):
    if isinstance(o, list):
        for x in o:
            yield from _walk(x)
    elif isinstance(o, dict):
        yield o
        for v in o.values():
            yield from _walk(v)


TIPOS_LD = ("House", "Apartment", "SingleFamilyResidence", "Residence", "Accommodation")


def _ld_inmueble(soup):
    for o in _walk(_jsonld(soup)):
        t = o.get("@type")
        t = t if isinstance(t, str) else " ".join(t) if isinstance(t, list) else ""
        if any(k in t for k in TIPOS_LD) or "geo" in o:
            return o
    return {}


# ---------------------------------------------------------------------------
def _coord_b64(html, variable):
    """Plusvalía guarda las coordenadas del mapa de la ficha en base64 (mapLatOf / mapLngOf)."""
    m = re.search(variable + r'\s*=\s*"([^"]+)"', html)
    if not m:
        return None
    try:
        return float(base64.b64decode(m.group(1)).decode())
    except Exception:
        return None


def _caracteristicas_generales(html):
    """Bloque 'generalFeatures' de la ficha: {categoría: {id: {label, value?}}} -> {categoría: ["label=valor", ...]}."""
    for linea in html.split("\n"):
        if "'generalFeatures'" in linea:
            m = re.search(r"'generalFeatures'\s*:\s*(\{.*\})\s*,?\s*$", linea)
            if not m:
                return None
            try:
                gf = json.loads(m.group(1))
            except Exception:
                return None
            return {cat: [f"{x.get('label', '').strip()}" + (f"={x['value']}" if x.get("value") not in (None, "") else "")
                          for x in items.values()] for cat, items in gf.items()}
    return None


def detalle_plusvalia(html):
    soup = BeautifulSoup(html, "html.parser")
    feats = [li.get_text(" ", strip=True)
             for li in soup.select("#section-icon-features-property li, .icon-feature")]
    row = pv_parse_features(feats)
    ld = _ld_inmueble(soup)
    addr = ld.get("address") or {}
    desc_el = soup.select_one("#longDescription, [data-qa='POSTING_DESCRIPTION'], .section-description")
    desc = desc_el.get_text(" ", strip=True) if desc_el else ld.get("description")
    row.update({
        "tipo_ld": ld.get("@type"),
        "parroquia_ld": addr.get("addressRegion"),
        "calle_ld": addr.get("streetAddress"),
        "descripcion": limpiar_contactos(desc),
        "lat": _coord_b64(html, "mapLatOf"),
        "lon": _coord_b64(html, "mapLngOf"),
        "caracteristicas": json.dumps(_caracteristicas_generales(html), ensure_ascii=False),
        # NO se guarda ld["telephone"]
    })
    return row


AMEN_SEP = "|"


def detalle_properati(html):
    soup = BeautifulSoup(html, "html.parser")
    ld = _ld_inmueble(soup)
    geo = ld.get("geo") or {}
    offers = ld.get("offers") or {}
    specs = {}
    for el in soup.select(".place-features__values"):
        key = (el.get("data-test") or "").replace("-value", "")
        specs[key] = el.get_text(" ", strip=True)
    textos = [e.get_text(" ", strip=True) for e in soup.find_all(["li", "span", "div"])
              if e.get_text(strip=True) and len(e.get_text(strip=True)) < 40 and not e.find(["li", "div"])]
    medios = next((first_float(t) for t in textos if re.search(r"medio[s]? baño", t, re.I)), None)
    banos = next((first_float(t) for t in textos if re.fullmatch(r"\d+(?:,\d)?\s*baños?", t, re.I)), None)
    amen = [e.get_text(" ", strip=True) for e in soup.select(".facilities__item")]
    desc_el = soup.select_one(".description")
    desc = desc_el.get_text(" ", strip=True) if desc_el else ld.get("description")

    antig_txt = next((v for k, v in specs.items() if "age" in k or "antig" in k), None)
    if antig_txt is None and desc:
        m = re.search(r"(\d{1,2})\s*años de (?:antigüedad|construida|construcción)|(?:a|por) estrenar",
                      desc, re.I)
        antig_txt = m.group(0) if m else None

    return {
        "tipo_ld": ld.get("@type"),
        "tipo_vivienda": specs.get("property-type"),
        "operacion": specs.get("operation-type"),
        "planta": first_float(specs.get("floor")),
        "lat": float(geo["latitude"]) if geo.get("latitude") else None,
        "lon": float(geo["longitude"]) if geo.get("longitude") else None,
        "precio_ld": to_int(offers.get("price")),
        "moneda_ld": offers.get("priceCurrency"),
        "m2_ld": first_float((ld.get("floorSize") or {}).get("value")),
        "habitaciones_ld": ld.get("numberOfBedrooms"),
        "banos_ld": ld.get("numberOfBathroomsTotal"),
        "banos": banos,
        "medios_banos": medios,
        "antiguedad_texto": antig_txt,
        "antiguedad_anios": parse_antiguedad(antig_txt),
        "amenidades": AMEN_SEP.join(amen) if amen else None,
        "descripcion": limpiar_contactos(desc),
    }


PARSERS = {"plusvalia": detalle_plusvalia, "properati": detalle_properati}


def candidatos(fuente):
    path = os.path.join(DATA_RAW, f"{fuente}.csv")
    regs = leer_registros(path)
    if not regs:
        return pd.DataFrame()
    df = pd.DataFrame(regs)
    df = df[(df["es_proyecto"] != True) & df["precio"].notna()]  # noqa: E712
    df = df.drop_duplicates(subset="id")[["id", "url"]].copy()
    df["url"] = df["url"].astype(str).str.split("?").str[0]   # robots.txt: sin n_src=
    return df


def correr(fuente):
    ensure_dirs()
    out_csv = os.path.join(DATA_RAW, f"{fuente}_detalles.csv")
    hechos = pd.DataFrame(leer_registros(out_csv)) if leer_registros(out_csv) else pd.DataFrame(columns=["id"])
    ya = set(hechos["id"].astype(str))
    rows = hechos.to_dict("records")
    pend = [r for r in candidatos(fuente).to_dict("records") if str(r["id"]) not in ya]
    print(f"[detalles {fuente}] {len(pend)} fichas pendientes ({len(ya)} ya descargadas)")
    try:
        for i, r in enumerate(pend, 1):
            html = fetch_text(r["url"])
            d = {"id": r["id"], "fecha_extraccion_detalle": hoy(), "ficha_disponible": html is not None}
            if html:
                d.update(PARSERS[fuente](html))
            rows.append(d)
            if i % 10 == 0 or i == len(pend):
                pd.DataFrame(rows).to_csv(out_csv, index=False)
                print(f"    {i}/{len(pend)}")
    except BlockedError as e:
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        print(f"\n[detalles {fuente} DETENIDO] {e}")
        return False
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    return True


def main(fuentes=("plusvalia", "properati")):
    return all([correr(f) for f in fuentes])


if __name__ == "__main__":
    args = sys.argv[1:] or ["plusvalia", "properati"]
    sys.exit(0 if main(args) else 1)
