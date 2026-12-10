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
Plusvalía (plusvalia.com) — casas y departamentos en venta, Valle de los Chillos.

Criterios de búsqueda (ver config.py):
  URL base: https://www.plusvalia.com/venta/{casas|departamentos}/pichincha/quito/{zona}
  zonas = config.PLUSVALIA_ZONAS_INCLUIDAS

- 30 anuncios por página. robots.txt solo permite hasta la página 5 (?page=2..5) =>
  máximo 150 anuncios por búsqueda. Si una búsqueda tiene más, se parte por rangos
  de precio (?price=min,max) hasta que cada parte tenga <= 150.
- Se guardan TODAS las tarjetas leídas (también los proyectos, marcados con
  es_proyecto=True) para poder reportar cuántos registros elimina cada filtro.
- No se guarda el nombre de la inmobiliaria ni datos de contacto.
- Guarda progreso: si se corta, al volver a correr continúa.

Uso (desde la raíz del repo):  python -m scraping.plusvalia
Salida: data/raw/plusvalia.csv
"""

import json
import os
import re
import sys

import pandas as pd
from bs4 import BeautifulSoup

from . import config
from .comun import (leer_registros, DATA_RAW, BlockedError, ensure_dirs, fetch_text, first_float,
                    hoy, limpiar_contactos, parse_antiguedad, to_int)

BASE = "https://www.plusvalia.com/venta/{tipo}/pichincha/quito/{zona}"
MAX_PAGES, PER_PAGE = 5, 30
MAX_PER_SEARCH = MAX_PAGES * PER_PAGE
MIN_RANGE_WIDTH = 2_000
PRICE_MAX = 5_000_000

OUT_CSV = os.path.join(DATA_RAW, "plusvalia.csv")
STATE_JSON = os.path.join(DATA_RAW, "plusvalia_state.json")


def build_url(base, pmin=None, pmax=None, page=1):
    params = []
    if pmin is not None or pmax is not None:
        params.append(f"price={'' if pmin is None else int(pmin)},{'' if pmax is None else int(pmax)}")
    if page > 1:
        params.append(f"page={page}")
    return base + ("?" + "&".join(params) if params else "")


def fetch(url):
    html = fetch_text(url)
    return BeautifulSoup(html or "", "html.parser")


def parse_total(soup):
    h1 = soup.find("h1")
    m = re.match(r"\s*([\d\.]+)", h1.get_text()) if h1 else None
    return to_int(m.group(1)) if m else 0


def parse_features(spans):
    """Lista de textos tipo '230 m² tot.', '3 hab.', 'A estrenar' -> dict."""
    out = dict(m2_total=None, m2_cubiertos=None, habitaciones=None, banos=None,
               medios_banos=None, estacionamientos=None, antiguedad_anios=None,
               antiguedad_texto=None)
    for s in spans:
        t = s.lower().replace("\xa0", " ")
        v = first_float(t)
        if "m²" in t and "tot" in t:
            out["m2_total"] = v
        elif "m²" in t and "cub" in t:
            out["m2_cubiertos"] = v
        elif "hab" in t or "dorm" in t:
            out["habitaciones"] = v
        elif "medio" in t and "baño" in t:
            out["medios_banos"] = v
        elif "baño" in t:
            out["banos"] = v
        elif "estac" in t:
            out["estacionamientos"] = v
        elif "estrenar" in t or "año" in t:
            out["antiguedad_texto"] = s
            out["antiguedad_anios"] = parse_antiguedad(s)
    return out


def parse_card(card, meta):
    get = lambda qa: card.find(attrs={"data-qa": qa})
    price_el, feat_el = get("POSTING_CARD_PRICE"), get("POSTING_CARD_FEATURES")
    loc_el, desc_el = get("POSTING_CARD_LOCATION"), get("POSTING_CARD_DESCRIPTION")
    addr_el = None
    if loc_el is not None and loc_el.parent is not None:
        addr_el = loc_el.parent.find(class_=re.compile("location-address"))

    price_txt = price_el.get_text(" ", strip=True) if price_el else None
    location = loc_el.get_text(" ", strip=True) if loc_el else None
    desc = desc_el.get_text(" ", strip=True) if desc_el else None
    spans = [s.get_text(" ", strip=True) for s in feat_el.find_all("span")] if feat_el else []
    es_proyecto = "DEVELOPMENT" in (card.get("data-qa") or "")

    row = {
        "fuente": "plusvalia",
        "id": card.get("data-id"),
        # sin "?n_src=..." : el robots.txt de Plusvalía prohíbe URLs con n_src=
        "url": "https://www.plusvalia.com" + (card.get("data-to-posting") or "").split("?")[0],
        "tipo_busqueda": meta["tipo"],
        "etiqueta_busqueda": meta["zona"],
        "url_busqueda": meta["url"],
        "fecha_extraccion": hoy(),
        "es_proyecto": es_proyecto,
        "precio_texto": price_txt,
        "moneda": "USD" if price_txt and "USD" in price_txt else None,
        "precio": to_int(price_txt) if price_txt and not es_proyecto else None,
        "direccion": addr_el.get_text(" ", strip=True) if addr_el else None,
        "ubicacion": location,
        "descripcion_corta": limpiar_contactos(desc),
    }
    row.update(parse_features(spans) if not es_proyecto else {})
    return row


def parse_page(soup, meta):
    cards = soup.find_all(attrs={"data-qa": re.compile(r"^posting (PROPERTY|DEVELOPMENT)$")})
    return [parse_card(c, meta) for c in cards]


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


def scrape(base, meta, rows, state, pmin=None, pmax=None):
    key = f"{base}|{pmin},{pmax}"
    if key in state["done"]:
        return
    url1 = build_url(base, pmin, pmax, 1)
    soup = fetch(url1)
    h1 = soup.find("h1").get_text(" ", strip=True) if soup.find("h1") else ""
    if re.search(r"en Quito, Pichincha\s*$", h1):
        # La zona no existe y el sitio redirigió a todo Quito: no se descarga nada.
        print(f"    AVISO: la zona '{meta['zona']}' ya no existe en Plusvalía (redirige a Quito); se omite")
        state["done"].append(key)
        return
    total = parse_total(soup)

    if total > MAX_PER_SEARCH:
        lo = 0 if pmin is None else pmin
        hi = PRICE_MAX if pmax is None else pmax
        if hi - lo > MIN_RANGE_WIDTH:
            mid = (lo + hi) // 2
            print(f"    {meta['tipo']}/{meta['zona']} {lo}-{hi}: {total} -> se parte en dos")
            scrape(base, meta, rows, state, lo, mid)
            scrape(base, meta, rows, state, mid + 1, None if pmax is None else hi)
            return
        print(f"    AVISO {key}: {total} resultados, solo se leen 150 (límite robots.txt)")

    m = dict(meta, url=url1)
    n_pages = min(MAX_PAGES, max(1, -(-total // PER_PAGE)))
    got = parse_page(soup, m)
    for p in range(2, n_pages + 1):
        got += parse_page(fetch(build_url(base, pmin, pmax, p)), m)
    rows.extend(got)
    state["done"].append(key)
    state.setdefault("totales", {})[key] = total
    print(f"    {meta['tipo']}/{meta['zona']} [{pmin},{pmax}]: {total} anunciados, "
          f"{len(got)} leídos | ids únicos: {_save(rows, state)}")


def main():
    state = {"done": []}
    if os.path.exists(STATE_JSON):
        with open(STATE_JSON) as f:
            state = json.load(f)
    rows = leer_registros(OUT_CSV)
    try:
        for tipo, slug_tipo in config.PLUSVALIA_TIPOS.items():
            for zona in config.PLUSVALIA_ZONAS_INCLUIDAS:
                base = BASE.format(tipo=slug_tipo, zona=zona)
                print(f"[Plusvalía] {tipo} en {zona}")
                scrape(base, {"tipo": tipo, "zona": zona}, rows, state)
    except BlockedError as e:
        print(f"\n[Plusvalía DETENIDO] {e}\nGuardado: {_save(rows, state)} anuncios en {OUT_CSV}")
        return False
    print(f"[Plusvalía] listo: {_save(rows, state)} anuncios únicos en {OUT_CSV}")
    return True


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
