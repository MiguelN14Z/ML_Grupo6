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
Corre todo el proceso de extracción y une los datos.

Uso (desde la raíz del repo):
    python -m scraping.run_all              # listados de los 3 portales + unir   (~20 min)
    python -m scraping.run_all --detalles   # además baja las fichas individuales (~2 h más)

Si un portal bloquea, los demás siguen; vuelve a correr más tarde y cada scraper
retoma donde quedó. Al final se generan los archivos de data/ con lo que haya.
"""

import sys

from . import detalles, limpieza, plusvalia, properati, remax, unir


def main(con_detalles=False):
    resultados = {}
    for nombre, mod in [("Properati", properati), ("Plusvalía", plusvalia), ("RE/MAX", remax)]:
        print(f"\n===== {nombre} =====")
        try:
            resultados[nombre] = mod.main()
        except Exception as e:  # un portal que cambió su HTML no debe frenar a los demás
            print(f"[{nombre}] error inesperado: {e!r}")
            resultados[nombre] = False

    if con_detalles:
        print("\n===== Fichas individuales =====")
        try:
            resultados["Fichas"] = detalles.main()
        except Exception as e:
            print(f"[Fichas] error inesperado: {e!r}")
            resultados["Fichas"] = False

    print("\n===== Uniendo fuentes =====")
    unir.main()

    print("\n===== Limpieza =====")
    limpieza.main()

    incompletos = [n for n, ok in resultados.items() if not ok]
    if incompletos:
        print(f"\nQuedaron incompletos: {', '.join(incompletos)}. Vuelve a correr para retomarlos.")


if __name__ == "__main__":
    main(con_detalles="--detalles" in sys.argv)
