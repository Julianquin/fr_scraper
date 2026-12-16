"""
Lector de Ciencuadras, el tercer portal: vivienda en venta de Cali, Jamundí y Yumbo.

Con permiso del portal (16-dic-2026, lo gestionó el dueño del proyecto): sus condiciones prohíben extraer datos sin
autorización, así que esto no se amplía a otra ciudad, a arriendos ni a otro uso sin confirmarlo antes con ellos. Se lee
solo lo público que anuncia su robots.txt (el sitemap y la página de cada aviso), despacio y diciendo quiénes somos: el
User-Agent es el nuestro, no el de un navegador. Si responde con un bloqueo, se para (Bloqueado): no se salta.

Lo que hay (exploración del 16-dic):
  - sitemap-index-detalles-inmuebles-venta.xml: un archivo por municipio (cali, cali-1, cali-2, jamundi, yumbo…), con la
    URL de cada aviso. El lastmod es el mismo para todos: no dice cuál cambió.
  - La página de cada aviso trae sus datos en JSON (`<script id="detail-state">`): precio, áreas, habitaciones, baños,
    piso, estrato, administración, barrio, coordenadas y la fecha de publicación (`generalData`).
  - Y, en `suggestedProperties`, 100 viviendas cercanas con su precio: abriendo unas pocas páginas bien elegidas se
    vigila el precio de casi todas.
  - También trae el nombre, los teléfonos y los correos de los asesores, y la dirección: NO se guardan.

Cómo se lee cada día (`barrer`):
  1. El sitemap: qué avisos hay hoy (altas y ausencias).
  2. La página de los nuevos.
  3. Los conocidos: se abre el que lleva más tiempo sin leerse entre los que hoy nadie ha nombrado; sus 100 vecinos
     quedan vistos con su precio de hoy. Si el precio de un vecino cambió, se abre su página para confirmarlo.
  Con tope de minutos: lo que no quepa se queda con lo último que se supo y va primero mañana.

El id lleva el prefijo «CC»: los números del portal (7 cifras) pueden coincidir con los de otro.

Uso:
    python -m src.ciencuadras_http medir                         # cuántos avisos hay y qué leería hoy
    python -m src.ciencuadras_http barrer --minutos 90 [--max 200] [--subir]
El estado (altas, bajas, cambios de precio) lo lleva src/consolidar.py con --raiz cc_venta.
"""
from __future__ import annotations
import argparse
import json
import os
import random
import re
import time

import pandas as pd
import requests

from src.fincaraiz_http import NUMERICOS, guardar_parquet
from src.scraper_http import carpetas, hoy

RAIZ = "cc_venta"
BASE = "https://www.ciencuadras.com"
INDICE = f"{BASE}/sitemap-index-detalles-inmuebles-venta.xml"
MUNICIPIOS = {"cali": "Cali", "jamundi": "Jamundí", "yumbo": "Yumbo"}
TIPOS = {"apartamento": "Apartamento", "apartaestudio": "Apartaestudio", "casa": "Casa"}      # solo vivienda
AGENTE = os.environ.get("CC_AGENTE") or "LectorMercadoVivienda/1.0 (lector automatico autorizado)"
PAUSA = 4.0                         # s entre peticiones: 15 por minuto
_ULTIMA = [0.0]
_LOC = re.compile(r"<loc>\s*(.*?)\s*</loc>")
_AVISO = re.compile(r"/inmueble/([a-z-]+?)-en-(?:arriendo-o-)?venta-.*-(\d+)$")
_ESTADO = re.compile(r'<script id="detail-state" type="application/json">(.*?)</script>', re.S)


# Los datos de contacto que el anunciante escribe dentro de la descripción (9 % de los avisos el 16-dic): fuera también
_CONTACTO = re.compile(r"(?:\+?57[\s.-]?)?(?<!\d)3\d{2}[\s.-]?\d{3}[\s.-]?\d{2}[\s.-]?\d{2}(?!\d)|\S+@\S+\.\w+")
_ESCAPES = {"&q;": '"', "&a;": "&", "&s;": "'", "&l;": "<", "&g;": ">"}      # los de Angular (TransferState)


def estado_pagina(texto: str) -> dict | None:
    """Los datos del aviso dentro de su página, o None si no los trae."""
    m = _ESTADO.search(texto)
    if not m:
        return None
    d = json.loads(re.sub("&[qaslg];", lambda x: _ESCAPES[x.group()], m.group(1)))
    return next((v for k, v in d.items() if k.startswith("detail-property-")), None)


class Bloqueado(RuntimeError):
    """El portal no deja leer (403, 429 o su página de «Acceso denegado»): se para y se habla con ellos."""


def _get(sesion: requests.Session, url: str, reintentos: int = 3) -> str | None:
    """El texto de la página, o None si el aviso ya no existe."""
    for intento in range(1, reintentos + 1):
        if (falta := PAUSA - (time.monotonic() - _ULTIMA[0])) > 0:
            time.sleep(falta)
        _ULTIMA[0] = time.monotonic()
        try:
            r = sesion.get(url, headers={"User-Agent": AGENTE}, timeout=45)
        except requests.RequestException:
            if intento == reintentos:
                raise
            time.sleep(10 * intento)
            continue
        # Su página de bloqueo llega con un 404: sin mirar el texto, un bloqueo parecería miles de avisos retirados
        if r.status_code in (401, 403, 429) or r.headers.get("cf-mitigated") or "Acceso denegado" in r.text[:3000]:
            raise Bloqueado(f"{r.status_code} en {url}")
        if r.status_code in (404, 410):
            return None
        if r.status_code >= 500 and intento < reintentos:
            time.sleep(10 * intento)
            continue
        r.raise_for_status()
        return r.text
    return None


def avisos_sitemap(sesion: requests.Session) -> pd.DataFrame:
    """Las viviendas en venta que anuncia hoy el portal en MUNICIPIOS: id_inmueble, url, tipo y municipio."""
    indice = _get(sesion, INDICE) or ""
    filas = []
    for clave, nombre in MUNICIPIOS.items():
        archivos = [u for u in _LOC.findall(indice) if re.search(rf"venta-{clave}(?:-\d+)?\.xml$", u)]
        if not archivos:            # otro formato: mejor parar que dar a todos por ausentes
            raise RuntimeError(f"El sitemap no trae el archivo de {nombre}: ¿cambió?")
        for archivo in archivos:
            texto = _get(sesion, archivo)
            if not texto or "<urlset" not in texto:
                raise RuntimeError(f"No se pudo leer {archivo}")
            for u in _LOC.findall(texto):
                if (m := _AVISO.search(u)) and m.group(1) in TIPOS:
                    filas.append({"id_inmueble": "CC" + m.group(2), "url": u, "tipo": TIPOS[m.group(1)], "municipio": nombre})
    return pd.DataFrame(filas).drop_duplicates("id_inmueble").reset_index(drop=True)


def _num(x) -> float | None:
    try:
        return float(x) if x not in (None, "") else None
    except (TypeError, ValueError):
        return None


def codigo_antiguedad(años) -> float | None:
    """Los años de construida → el código de antigüedad de FincaRaíz (fuente_http.ANTIGUEDAD: 1 = menos de 1 año,
    2 = 1 a 8, 3 = 9 a 15, 4 = 16 a 30, 5 = más de 30). El portal manda 0 también cuando no lo sabe: sin dato."""
    a = _num(años)
    if a is None or a <= 0 or a > 150:
        return None
    return 2.0 if a <= 8 else 3.0 if a <= 15 else 4.0 if a <= 30 else 5.0


def aplanar(d: dict, url: str) -> dict:
    """La ficha de un aviso → el esquema de los barridos (src/fincaraiz_http.aplanar). Sin asesores, teléfonos,
    correos ni dirección."""
    g, mapa = d["generalData"], (d.get("galleryData") or {}).get("map") or {}
    servicios = [c.get("label") for c in (d.get("commonZonesProperty") or []) if c.get("label")]
    privada, construida = _num(g.get("privateArea")), _num(g.get("builtArea"))
    barrio = (g.get("neighborhoodName") or g.get("neighborhoodUser") or "").strip()
    fila = {
        "id_inmueble": f"CC{g['propertyId']}", "url": url, "tipo": g.get("propertyType"),
        "precio": g.get("price"), "administracion": g.get("adminValue") or None,
        "fecha_publicacion": str(g.get("publicationDate") or "")[:10] or None, "fecha_actualizacion": None,
        "habitaciones": g.get("bedRoomNum"), "banos": g.get("bathRoomNum"), "parqueaderos": g.get("parkingNum"),
        "m2": privada or construida or _num(g.get("totalArea")), "m2_construido": construida,
        "m2_terreno": g.get("loteArea"), "estrato": g.get("stratum"), "piso": g.get("floor"),
        "antiguedad": codigo_antiguedad(g.get("antiquity")), "estado": "Proyecto" if g.get("isProject") else "Usado",
        "latitud": mapa.get("lat"), "longitud": mapa.get("lon"), "departamento": g.get("departmentName"),
        "ciudad": g.get("cityName"), "localidad": None, "comuna": g.get("localityName"), "zona": None,
        "barrio": barrio if barrio and barrio != g.get("cityName") else None, "direccion": None,
        "anunciante": (d.get("dataStrip") or {}).get("realStateName"), "anunciante_id": g.get("userId"),
        "codigo_anunciante": str(g.get("propertyCode") or "").split("-", 1)[-1] or None,
        "destacado": 1 if g.get("outstanding") else 0,
        "etiquetas": json.dumps(["Proyecto"] if g.get("isProject") else [], ensure_ascii=False),
        "amenidades": "|".join(servicios) or None,
        "n_imagenes": len((d.get("galleryData") or {}).get("flatPhotos") or []),
        "descripcion": _CONTACTO.sub("", g.get("description") or "").strip() or None, "portal": "ciencuadras",
    }
    for k in NUMERICOS:
        fila[k] = _num(fila[k])
    if not (fila["latitud"] and fila["longitud"]):
        fila["latitud"] = fila["longitud"] = None
    return fila


def vecinos(d: dict) -> dict[str, float]:
    """{id: precio} de las viviendas cercanas en venta que nombra la ficha."""
    return {f"CC{v['id']}": float(v["sellingPrice"]) for v in d.get("suggestedProperties") or []
            if v.get("id") and v.get("typeTransaction") == "Venta" and _num(v.get("sellingPrice"))}


def ficha(sesion: requests.Session, url: str) -> tuple[dict, dict[str, float]] | None:
    """(fila, precios de sus vecinos) de un aviso; None si ya no está."""
    texto = _get(sesion, url)
    if texto is None:
        return None
    if not _ESTADO.search(texto):
        raise ValueError(f"La página no trae sus datos: {url}")
    d = estado_pagina(texto)
    if not d or not d.get("generalData") or not d["generalData"].get("propertyId"):
        return None
    return aplanar(d, url), vecinos(d)


def estado_previo() -> pd.DataFrame:
    from src.consolidar import rutas
    ruta = rutas(RAIZ).avisos
    return pd.read_parquet(ruta) if ruta.exists() else pd.DataFrame(columns=["id_inmueble", "precio", "leido", "estado_aviso"])


def barrer(minutos: float = 90, maximo: int | None = None, subir: bool = False) -> dict:
    """Un barrido: deja el crudo del día y su reporte.json (y los sube a R2 con `subir`)."""
    fecha, t0, sesion = hoy(), time.monotonic(), requests.Session()
    sm = avisos_sitemap(sesion)
    urls = sm.set_index("id_inmueble")["url"]
    previo = estado_previo()
    previo = previo[previo["id_inmueble"].isin(urls.index)].drop_duplicates("id_inmueble").set_index("id_inmueble")
    print(f"🗺️  {len(sm):,} viviendas en el sitemap · {len(previo):,} conocidas · {len(sm) - len(previo):,} por leer", flush=True)

    filas, visto, errores, idos = {}, {}, 0, set()
    nuevos = [i for i in urls.index if i not in previo.index]
    random.Random(fecha).shuffle(nuevos)        # si no caben todos, que lo leído sea una muestra justa de la ciudad
    es_nuevo = set(nuevos)
    # Los conocidos, del que lleva más tiempo sin leerse al más reciente
    viejos = list(previo["leido"].fillna("").sort_values(kind="stable").index) if len(previo) else []
    confirmar: list[str] = []

    def queda() -> bool:
        return (time.monotonic() - t0) / 60 < minutos and (maximo is None or len(filas) + errores + len(idos) < maximo)

    def leer(i: str) -> None:
        nonlocal errores
        try:
            r = ficha(sesion, urls[i])
        except Bloqueado:
            raise
        except Exception as e:  # noqa: BLE001 — una página rara no tumba el barrido
            errores += 1
            print(f"   ⚠️  {i}: {type(e).__name__}: {e}", flush=True)
            return
        if r is None:
            idos.add(i)
            return
        fila, cerca = r
        filas[i] = fila | {"id_inmueble": i, "leido": fecha}
        visto[i] = fila["precio"]
        for j, precio in cerca.items():
            if j in urls.index and j not in visto:
                visto[j] = precio
                if j in previo.index and pd.notna(previo.at[j, "precio"]) and precio != previo.at[j, "precio"]:
                    confirmar.append(j)
        if len(filas) % 100 == 0:
            print(f"   {len(filas):,} páginas · {len(visto):,} viviendas con precio de hoy · {(time.monotonic() - t0) / 60:.0f} min", flush=True)

    bloqueo = None
    try:
        for i in nuevos + viejos:
            while confirmar and queda():
                if (j := confirmar.pop()) not in filas:
                    leer(j)
            if not queda():
                break
            if i not in filas and (i in es_nuevo or i not in visto):
                leer(i)
    except Bloqueado as e:
        bloqueo = str(e)
        print(f"🛑 {bloqueo}: paro aquí", flush=True)

    hoy_df = pd.DataFrame(filas.values())
    # Lo conocido que sigue anunciado y hoy no se abrió: con lo último que se supo
    resto = previo.loc[[i for i in previo.index if i not in filas and i not in idos]].reset_index()
    if len(hoy_df):
        resto = resto.reindex(columns=hoy_df.columns)
    df = pd.concat([x for x in (hoy_df, resto) if len(x)], ignore_index=True) if len(hoy_df) or len(resto) else hoy_df
    reporte = {"fecha": fecha, "raiz": RAIZ, "paginas": len(filas) + len(idos), "errores_pagina": errores,
               "avisos_unicos": len(df), "total_nacional_declarado": len(sm), "cobertura": round(len(df) / max(len(sm), 1), 4),
               "precio_de_hoy": len(set(visto) & set(df["id_inmueble"])) if len(df) else 0,
               "sin_leer_aun": len(set(urls.index) - set(df["id_inmueble"]) - idos) if len(df) else len(sm),
               "ya_no_estan": len(idos), "bloqueo": bloqueo, "minutos": round((time.monotonic() - t0) / 60, 1)}
    print(json.dumps(reporte, ensure_ascii=False, indent=2))
    if df.empty:
        raise SystemExit("Sin avisos: no se guarda nada")
    destino = carpetas(RAIZ)[1] / fecha / f"{RAIZ}.parquet"
    destino.parent.mkdir(parents=True, exist_ok=True)
    from src.almacen import COMPRESION
    guardar_parquet(df, destino, compression=COMPRESION)
    (destino.parent / "reporte.json").write_text(json.dumps(reporte, ensure_ascii=False, indent=2))
    (destino.parent / "precios_vistos.json").write_text(json.dumps(visto))
    print(f"💾 {destino} ({destino.stat().st_size / 1e6:.1f} MB)")
    if subir:
        from src import almacen
        almacen.subir_archivo(destino, f"raw/{RAIZ}_http/fecha={fecha}/scrape.parquet")
        almacen.subir_archivo(destino.parent / "reporte.json", f"raw/{RAIZ}_http/fecha={fecha}/reporte.json")
    return reporte


def main() -> None:
    p = argparse.ArgumentParser(description="Ciencuadras: vivienda en venta de Cali, Jamundí y Yumbo (con permiso)")
    sub = p.add_subparsers(dest="accion", required=True)
    sub.add_parser("medir")
    b = sub.add_parser("barrer")
    b.add_argument("--minutos", type=float, default=90)
    b.add_argument("--max", type=int, help="como mucho estas páginas (pruebas)")
    b.add_argument("--subir", action="store_true")
    a = p.parse_args()
    if a.accion == "medir":
        sm = avisos_sitemap(requests.Session())
        print(sm.groupby(["municipio", "tipo"]).size().unstack(fill_value=0))
        print(f"{len(sm):,} viviendas · {(~sm['id_inmueble'].isin(estado_previo()['id_inmueble'])).sum():,} sin leer")
    else:
        barrer(a.minutos, a.max, a.subir)


if __name__ == "__main__":
    main()
