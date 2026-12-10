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
"""Funciones compartidas por los scrapers.

Extracción responsable (según la consigna del proyecto):
- Pausa de 3 a 6 s entre peticiones y robots.txt respetado.
- Si un sitio bloquea (403/429/503 o desafío anti-bots), el scraper se DETIENE.
  No se evaden bloqueos, autenticación ni CAPTCHA.
- No se guardan nombres, teléfonos ni correos de anunciantes. En el texto libre
  (descripciones) se reemplazan teléfonos, correos y enlaces por marcadores.
- No se guardan páginas HTML originales ni capturas.
"""

import datetime as dt
import os
import random
import re
import time

import requests

DATA_RAW = os.path.join("data", "raw")
DELAY = (3.0, 6.0)  # segundos de espera entre peticiones

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/130.0 Safari/537.36"
    ),
    "Accept-Language": "es-EC,es;q=0.9",
}

session = requests.Session()
session.headers.update(HEADERS)


class BlockedError(RuntimeError):
    """El sitio respondió con un bloqueo o un desafío anti-bots."""


def hoy():
    return dt.date.today().isoformat()


def fetch_text(url, delay=DELAY):
    """GET con pausa aleatoria. Si el sitio bloquea, lanza BlockedError."""
    time.sleep(random.uniform(*delay))
    for intento in range(1, 6):
        try:
            r = session.get(url, timeout=30)
            break
        except (requests.ConnectionError, requests.Timeout) as e:
            # Sin internet (p. ej. la computadora se suspendió): esperar y reintentar
            espera = 30 * intento
            print(f"    Sin conexión ({type(e).__name__}). Reintento {intento}/5 en {espera} s...")
            time.sleep(espera)
    else:
        raise BlockedError("No hay conexión a internet después de 5 intentos. "
                           "Vuelve a correr el comando cuando tengas internet: continúa donde quedó.")
    head = r.text[:20000]
    desafio = r.status_code in (202, 401, 403, 405, 429, 503) or \
        (r.status_code == 200 and not r.text.strip())
    if desafio or "Just a moment" in head or "cf-challenge" in head:
        # 202 con cuerpo vacío = desafío del firewall (p. ej. RE/MAX); 403/429/503 = bloqueo
        raise BlockedError(
            f"El sitio bloqueó la petición (HTTP {r.status_code}) en {url}. "
            "No se intenta evadir la protección: espera un rato y vuelve a correr "
            "(el progreso queda guardado) o córrelo desde tu computadora en vez de Colab."
        )
    if r.status_code in (404, 410):   # el anuncio ya no existe (vendido o retirado)
        return None
    r.raise_for_status()
    return r.text


def to_int(txt):
    """'USD 1.250.000' -> 1250000 ; None si no hay dígitos."""
    if txt is None:
        return None
    digits = re.sub(r"[^\d]", "", str(txt))
    return int(digits) if digits else None


def first_float(txt):
    """'2,5 baños' -> 2.5 ; '145 m²' -> 145.0 ; None si no hay número."""
    if txt is None:
        return None
    m = re.search(r"(\d+(?:[.,]\d+)?)", str(txt))
    return float(m.group(1).replace(",", ".")) if m else None


def parse_antiguedad(txt):
    """'A estrenar' -> 0 ; '20 años' -> 20 ; None si no se puede leer."""
    if not txt:
        return None
    t = str(txt).lower()
    if "estrenar" in t or "nuevo" in t:
        return 0
    m = re.search(r"(\d+)\s*año", t)
    return int(m.group(1)) if m else None


PHONE_RE = re.compile(r"(?:\+?593[\s\-/]*)?\d(?:[\s\-/\.]*\d){6,}")
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.I)


# Firmas de agentes: "Cbr. Nombre Apellido", "Lic. ...", "Asesora Inmobiliaria ...", "Ver datos" (contacto oculto)
FIRMA_RE = re.compile(
    r"ver datos|\bcbr\b\.?|\blic\.|licencia\s*(?:n[ro°º]|#)|asesor[ao]?s?\s+(?:inmobiliari|comercial)|"
    r"agente\s+inmobiliari|cont[aá]ct(?:enos|anos|ame|e|ar)\b|ll[aá]m(?:enos|anos|ame)\b|whatsapp|"
    r"agenda (?:tu|su) visita|informes?\s*:", re.I)
TITULO_NOMBRE_RE = re.compile(r"\b(?:Cbr|Lic|Ing|Arq|Sr|Sra|Srta|Dr|Dra)\.?\s+(?:[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+\s*){1,4}")


def quitar_firma(texto):
    """Corta la firma/contacto del final del anuncio (desde el primer marcador ubicado
    en el último 45 % del texto) y borra 'Cbr./Lic./Ing. Nombre Apellido' en cualquier parte.
    Reduce, pero no garantiza eliminar, nombres propios en el texto libre."""
    if not texto or not isinstance(texto, str):
        return texto
    corte = len(texto)
    for m in FIRMA_RE.finditer(texto):
        if m.start() >= 0.55 * len(texto):
            corte = m.start()
            break
    return TITULO_NOMBRE_RE.sub("[nombre]", texto[:corte]).strip()


def limpiar_contactos(texto):
    """Quita teléfonos, correos, enlaces y firmas de agentes de un texto libre."""
    if not texto or not isinstance(texto, str):
        return texto
    texto = URL_RE.sub("[url]", texto)
    texto = EMAIL_RE.sub("[email]", texto)
    texto = PHONE_RE.sub("[tel]", texto)
    return quitar_firma(texto)


def leer_registros(path):
    """Lee un CSV de progreso; si no existe o está vacío devuelve []."""
    import pandas as pd
    if not os.path.exists(path) or os.path.getsize(path) < 5:
        return []
    try:
        return pd.read_csv(path).to_dict("records")
    except pd.errors.EmptyDataError:
        return []


def ensure_dirs():
    os.makedirs(DATA_RAW, exist_ok=True)
