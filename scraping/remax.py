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
RE/MAX Ecuador (remax.com.ec) — anuncios en venta.

Criterio de búsqueda:
  https://www.remax.com.ec/listings/buy?page=N&pageSize=100&sort=-createdAt
  (todo el país; el filtro de tipo y de sector se aplica después en unir.py
   para poder reportar cuántos registros elimina cada filtro).

- El sitio trae los anuncios como JSON dentro del HTML (<script id="ng-state">).
- Aporta coordenadas (lat/lon) y m² de terreno, construidos y cubiertos.
- No se guardan nombres, correos ni teléfonos de agentes (el JSON los trae; se descartan).
- RE/MAX usa un firewall que responde HTTP 202 vacío si detecta demasiadas peticiones.
  En ese caso el scraper se detiene; vuelve a correrlo más tarde y continúa.

Uso (desde la raíz del repo):  python -m scraping.remax
Salida: data/raw/remax.csv
"""

import json
import os
import sys

import pandas as pd
from bs4 import BeautifulSoup

from .comun import leer_registros, DATA_RAW, BlockedError, ensure_dirs, fetch_text, hoy

BASE = "https://www.remax.com.ec"
PAGE_SIZE = 100
OUT_CSV = os.path.join(DATA_RAW, "remax.csv")
STATE_JSON = os.path.join(DATA_RAW, "remax_state.json")


def page_url(n):
    return f"{BASE}/listings/buy?page={n}&pageSize={PAGE_SIZE}&sort=-createdAt"


def extract_block(html):
    """Devuelve el bloque {page,totalPages,totalItems,data:[...]} del JSON ng-state."""
    soup = BeautifulSoup(html or "", "html.parser")
    el = soup.find("script", id="ng-state")
    if el is None:
        raise BlockedError("La página no trae <script id='ng-state'> (posible desafío del firewall).")
    state = json.loads(el.string or el.get_text())
    blocks = [v["b"]["data"] for v in state.values()
              if isinstance(v, dict) and isinstance(v.get("b"), dict)
              and isinstance(v["b"].get("data"), dict)
              and isinstance(v["b"]["data"].get("data"), list)]
    if not blocks:
        raise ValueError("ng-state sin lista de anuncios (¿cambió el sitio?)")
    return max(blocks, key=lambda b: b.get("totalItems") or 0)


def val(x):
    return x.get("value") if isinstance(x, dict) else x


def parse_item(it, url_busqueda):
    geo = it.get("geoLabel") or ""
    parts = [p.strip() for p in geo.split(",")]
    provincia = parts[-1] if parts else None
    canton = parts[-2] if len(parts) >= 2 else None
    resto = parts[:-2]
    coords = (it.get("location") or {}).get("coordinates") or [None, None]
    return {
        "fuente": "remax",
        "id": it.get("id"),
        "url": f"{BASE}/listings/{it.get('slug')}",
        "url_busqueda": url_busqueda,
        "fecha_extraccion": hoy(),
        "tipo_portal": val(it.get("type")),
        "operacion": val(it.get("operation")),
        "es_proyecto": bool(it.get("entrepreneurship")),
        "titulo": it.get("title"),
        "moneda": val(it.get("currency")),
        "precio": it.get("price") if it.get("priceExposure", True) else None,
        "expensas": it.get("expensesPrice"),
        "ubicacion": geo,
        "provincia": provincia,
        "canton": canton,
        "parroquia": resto[-1] if resto else None,
        "barrio": resto[0] if len(resto) >= 2 else None,
        "direccion": it.get("displayAddress"),
        "lon": coords[0],
        "lat": coords[1],
        "habitaciones": it.get("bedrooms"),
        "banos": it.get("bathrooms"),
        "ambientes": it.get("totalRooms"),
        "m2_terreno": it.get("dimensionLand"),
        "m2_total": it.get("dimensionTotalBuilt"),
        "m2_cubiertos": it.get("dimensionCovered"),
    }


def _save(rows, state):
    ensure_dirs()
    df = pd.DataFrame(rows)
    if len(df):
        df = df.drop_duplicates(subset="id")
    if len(df):
        df.to_csv(OUT_CSV, index=False)
    with open(STATE_JSON, "w") as f:
        json.dump(state, f)
    return len(df)


def main():
    state = {"done_pages": [], "total_pages": None}
    if os.path.exists(STATE_JSON):
        with open(STATE_JSON) as f:
            state = json.load(f)
    rows = leer_registros(OUT_CSV)
    try:
        n = 0
        while state["total_pages"] is None or n < state["total_pages"]:
            if n in state["done_pages"]:
                n += 1
                continue
            url = page_url(n)
            block = extract_block(fetch_text(url))
            state["total_pages"] = block.get("totalPages") or 1
            got = [parse_item(it, url) for it in block["data"]]
            rows += got
            state["done_pages"].append(n)
            print(f"  [RE/MAX] página {n + 1}/{state['total_pages']}: {len(got)} anuncios | total: {_save(rows, state)}")
            n += 1
    except BlockedError as e:
        print(f"\n[RE/MAX DETENIDO] {e}\nGuardado: {_save(rows, state)} anuncios en {OUT_CSV}")
        return False
    print(f"[RE/MAX] listo: {_save(rows, state)} anuncios en {OUT_CSV}")
    return True


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
