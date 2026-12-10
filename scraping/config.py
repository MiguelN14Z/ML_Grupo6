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
Definición del sector de trabajo del Grupo 6: VALLE DE LOS CHILLOS.

La consigna pide registrar la definición geográfica usada y las etiquetas de
ubicación aceptadas en cada fuente. Todo eso está aquí, en un solo lugar.

Definición geográfica
---------------------
Valle de los Chillos = parroquias del DMQ al suroriente de Quito
(Conocoto, Alangasí, La Merced, Amaguaña, Guangopolo, Píntag) + el cantón
Rumiñahui completo (Sangolquí, San Rafael, San Pedro de Taboada, Cotogchoa,
Rumipamba de Rumiñahui, Fajardo, Capelo, Selva Alegre, etc.).

Tipos de inmueble: casas y departamentos en venta, con precio en USD.
Se excluyen arriendos, terrenos, locales, oficinas, suites y proyectos
(anuncios de desarrollos con rango de precios "desde USD ...").
"""

SECTOR = "Valle de los Chillos"
TIPOS_VALIDOS = ("casa", "departamento")

# ---------------------------------------------------------------------------
# Plusvalía: cada etiqueta es un slug de /venta/{tipo}/pichincha/quito/{slug}
# (Plusvalía agrupa Rumiñahui dentro de "Quito"). Lista sacada del sitemap
# público de listados y revisada con las direcciones de los anuncios.
# ---------------------------------------------------------------------------
PLUSVALIA_TIPOS = {"casa": "casas", "departamento": "departamentos"}
PLUSVALIA_ZONAS_INCLUIDAS = [
    "los-chillos", "conocoto", "sangolqui", "san-rafael", "alangasi",
    "la-armenia", "ruminahui", "capelo", "el-tingo", "fajardo", "amaguana",
    "la-merced", "el-triangulo", "guangopolo",
]
PLUSVALIA_ZONAS_EXCLUIDAS = {
    "amagasi": "Amagasí del Inca, norte de Quito (no es Alangasí)",
    "rumipamba": "barrio Rumipamba del norte de Quito (direcciones en Av. América, Mañosca)",
    "san-fernando": "urbanización San Fernando, noroccidente de Quito",
    "via-intervalles": "anuncios ubicados del lado de Cumbayá/Tumbaco",
}

# ---------------------------------------------------------------------------
# Properati: búsquedas /s/{zona}/{tipo}/venta
# "valle-los-chillos" = Conocoto, Alangasí, La Merced, San Rafael, Guangopolo, Píntag
# "ruminahui"         = cantón Rumiñahui (Sangolquí y demás)
# ---------------------------------------------------------------------------
PROPERATI_BUSQUEDAS = [
    ("valle-los-chillos", "casa"),
    ("valle-los-chillos", "departamento"),
    ("ruminahui", "casa"),
    ("ruminahui", "departamento"),
]

# ---------------------------------------------------------------------------
# RE/MAX: se recorre todo el listado nacional y se filtra por geoLabel
# ("Barrio, Parroquia, Cantón, Provincia").
# ---------------------------------------------------------------------------
REMAX_CANTONES_COMPLETOS = ["Rumiñahui"]
REMAX_PARROQUIAS_QUITO = ["Conocoto", "Alangasí", "La Merced", "Amaguaña",
                          "Guangopolo", "Píntag", "Pintag", "La Armenia", "El Tingo"]
