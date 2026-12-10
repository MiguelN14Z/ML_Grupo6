# ---------------------------------------------------------------------------
# Código generado con ayuda de IA (Claude, Anthropic). Consultas realizadas, descritas según la guía del curso:
#   1. Construir el dataset con web scraping propio de anuncios de casas y departamentos en
#      venta.
#   2. Limitar la extracción al Valle de los Chillos (no a todo Quito) y obtener un dataset de
#      tamaño medio a grande combinando varios portales además de Plusvalía (Properati,
#      RE/MAX), respetando robots.txt, con pausas entre peticiones y sin evadir bloqueos.
#   3. Ajustar el scraper a la consigna detallada del grupo 6: campos requeridos, bitácora de
#      filtros, deduplicación entre portales y sin guardar datos personales de los anunciantes.
# ---------------------------------------------------------------------------
"""
Properati (properati.com.ec) — casas y departamentos en venta, Valle de los Chillos.

Criterios de búsqueda (ver config.py):
  https://www.properati.com.ec/s/{zona}/{casa|departamento}/venta[/N]
  zonas: "valle-los-chillos" (parroquias del DMQ) y "ruminahui" (cantón Rumiñahui)

- 30 anuncios por página; robots.txt no limita la paginación.
- Se guardan TODAS las tarjetas (proyectos marcados con es_proyecto=True) para
  reportar cuántos registros elimina cada filtro.
- No se guarda el nombre de la inmobiliaria ni datos de contacto.
- Guarda progreso por página.

Uso (desde la raíz del repo):  python -m scraping.properati
Salida: data/raw/properati.csv
"""

import json
import os
import re
import sys

import pandas as pd
from bs4 import BeautifulSoup

from . import config
from .comun import (leer_registros, DATA_RAW, BlockedError, ensure_dirs, fetch_text, first_float,
                    hoy, to_int)

BASE = "https://www.properati.com.ec/s/{zona}/{tipo}/venta"
PER_PAGE = 30
OUT_CSV = os.path.join(DATA_RAW, "properati.csv")
STATE_JSON = os.path.join(DATA_RAW, "properati_state.json")


def page_url(base, n):
    return base if n == 1 else f"{base}/{n}"


def parse_total(soup):
    t = soup.title.get_text() if soup.title else ""
    m = re.match(r"\s*([\d\.]+)", t)
    return to_int(m.group(1)) if m else 0


def split_ubicacion(loc):
    """'La Armenia, Conocoto, Valle Los Chillos, Quito, Pichincha'
       -> barrio='La Armenia', parroquia='Conocoto', zona='Valle Los Chillos', canton='Quito'"""
    if not loc:
        return dict(barrio=None, parroquia=None, zona_portal=None, canton=None)
    parts = [p.strip() for p in loc.split(",") if p.strip()]
    if parts and parts[-1].lower() == "pichincha":
        parts = parts[:-1]
    canton = parts.pop() if parts and parts[-1] in ("Quito", "Rumiñahui") else None
    zona = parts.pop() if parts and parts[-1].lower().startswith(("valle", "norte", "sur", "centro")) else None
    return dict(barrio=parts[0] if parts else None,
                parroquia=parts[-1] if parts else None,
                zona_portal=zona, canton=canton)


def parse_card(a, meta):
    q = lambda sel: (a.select_one(sel).get_text(" ", strip=True) if a.select_one(sel) else None)
    txt = a.get_text(" ", strip=True)
    es_proyecto = "PROYECTO" in txt or "Desde $" in txt
    price_txt = q(".price")
    loc = q(".location")
    banos = first_float(q(".properties__bathrooms"))  # '2,5 baños' -> 2.5
    row = {
        "fuente": "properati",
        "id": a.get("data-idanuncio"),
        "url": a.get("data-url"),
        "tipo_busqueda": meta["tipo"],
        "etiqueta_busqueda": meta["zona"],
        "url_busqueda": meta["url"],
        "fecha_extraccion": hoy(),
        "es_proyecto": es_proyecto,
        "titulo": q(".title"),
        "precio_texto": price_txt,
        "moneda": "USD" if price_txt and "$" in price_txt else None,  # Properati EC publica en USD
        "precio": to_int(price_txt) if price_txt and not es_proyecto else None,
        "ubicacion": loc,
        "habitaciones": first_float(q(".properties__bedrooms")),
        "banos_tarjeta": banos,
        "m2_tarjeta": first_float(q(".properties__area")),
        # Properati solo muestra "Garage" cuando existe: si no aparece es DESCONOCIDO, no 0
        "garage_tarjeta": True if a.select_one(".properties__amenity__car_park") else None,
        "publicado": q(".published-date"),
    }
    row.update(split_ubicacion(loc))
    return row


def parse_page(soup, meta):
    return [parse_card(a, meta) for a in soup.select("article.snippet")]


def _save(rows, state):
    ensure_dirs()
    df = pd.DataFrame(rows)
    if len(df):
        df = df.drop_duplicates(subset=["id", "tipo_busqueda", "etiqueta_busqueda"])
    if len(df):
        df.to_csv(OUT_CSV, index=False)
    with open(STATE_JSON, "w") as f:
        json.dump(state, f)
    return df["id"].nunique() if len(df) else 0


def main():
    state = {"done": [], "n_pages": {}, "totales": {}}
    if os.path.exists(STATE_JSON):
        with open(STATE_JSON) as f:
            state = json.load(f)
    rows = leer_registros(OUT_CSV)

    try:
        for zona, tipo in config.PROPERATI_BUSQUEDAS:
            base = BASE.format(zona=zona, tipo=tipo)
            meta = {"zona": zona, "tipo": tipo, "url": base}
            if base not in state["n_pages"]:
                soup = BeautifulSoup(fetch_text(page_url(base, 1)) or "", "html.parser")
                total = parse_total(soup)
                state["totales"][base] = total
                state["n_pages"][base] = max(1, -(-total // PER_PAGE))
                print(f"[Properati] {tipo} en {zona}: {total} anuncios, {state['n_pages'][base]} páginas")
                rows += parse_page(soup, meta)
                state["done"].append(f"{base}#1")
                _save(rows, state)
            for n in range(2, state["n_pages"][base] + 1):
                key = f"{base}#{n}"
                if key in state["done"]:
                    continue
                got = parse_page(BeautifulSoup(fetch_text(page_url(base, n)) or "", "html.parser"), meta)
                rows += got
                state["done"].append(key)
                total = _save(rows, state)
                print(f"    página {n}/{state['n_pages'][base]}: {len(got)} anuncios | ids únicos: {total}")
                if not got:
                    break
    except BlockedError as e:
        print(f"\n[Properati DETENIDO] {e}\nGuardado: {_save(rows, state)} anuncios en {OUT_CSV}")
        return False
    print(f"[Properati] listo: {_save(rows, state)} anuncios únicos en {OUT_CSV}")
    return True


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
