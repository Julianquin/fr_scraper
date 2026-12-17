"""
FincaRaíz por su sitemap oficial de avisos (desde el 20-nov-2026).

Ese día el portal empezó a pedir un desafío del cortafuegos de AWS (HTTP 202 vacío, `x-amzn-waf-action: challenge`)
en sus páginas de resultados a partir de la 2, y el barrido por segmentos (src/scraper_http.py) ya no puede
recorrerlas. No se salta el desafío: se usa lo que el portal publica para los buscadores.

El sitemap de avisos (sitemap.xml, anunciado en su robots.txt) trae la URL de cada aviso publicado y la fecha de su
último cambio (lastmod), rehecho cada madrugada. De ahí sale:
  - qué avisos siguen publicados. El que no está cuenta una ausencia en `consolidar`, como en el barrido; las bajas
    siguen pidiendo 5 ausencias seguidas;
  - cuáles hay que leer: los nuevos, los que cambiaron desde la última vez que se leyeron (lastmod; medido el 20-nov:
    las bajadas de precio mueven el lastmod) y los que vuelven tras una baja. La página de cada aviso trae el mismo
    JSON que los listados: `aplanar` da las mismas columnas. Lo que no cambió se toma del estado de ayer.

El resultado tiene la forma del barrido (barrido_0.parquet, informe_0.csv y nacional.json en data/http[_arriendo]/),
así que `scraper_http juntar` y `consolidar` siguen igual.

Con tope de tiempo (`--minutos`, desde el 25-nov): la noche del 24-nov el portal movió el lastmod de ~28.800 avisos de
venta en dos horas (lo normal son 2.000–5.600 al día), hubo que leer 41.000 y el barrido agotó sus 5 h sin guardar
nada. Ahora se lee por orden de prioridad (los nuevos, los que vuelven tras una baja, los del Valle del Cauca —Cali,
Jamundí y Yumbo: la alerta, el canal y la fábrica— y el resto, el cambio más antiguo primero) hasta el tope; lo que
no da tiempo a leer se toma del estado de ayer (no cuenta como ausente) y queda en `sitemap_pendientes.json`, junto
al estado en R2, para leerse primero la noche siguiente (`--guardar-pendientes`, solo en el CI).

El 28-nov el portal se mudó a Cloudflare y cambió el sitemap: el índice viejo (cde-sitemap-listings-index.xml, un
archivo por tipo, operación y departamento) dio 404 y el barrido paró sin datos. El nuevo (sitemap.xml → fichas-1 …
fichas-6, 50.000 avisos cada uno) mezcla venta y arriendo: la operación sale de la URL de cada aviso
(…/apartamento-en-venta-en-pance-cali/3145829); el lastmod es solo la fecha. Medido ese día frente al estado: los mismos
id_inmueble y URL (99,4 %), el lastmod es la fecha de actualización del aviso (95 %; el resto cambió después), el
sitemap trae el 97,6 % del contador de venta (como antes) y los activos que ya no trae son bajas reales (muestra de 12:
404, redirigen con `addeletedid` o `active: false`). La ficha trae el mismo JSON: `aplanar` no cambia. Los avisos que
se ofrecen en venta y en arriendo a la vez (~450 activos en cada raíz) el sitemap viejo los ponía en los dos archivos y
el nuevo una sola vez, con una de las dos operaciones en la URL: siguen en la raíz en la que ya estaban activos. El
Valle del Cauca (la prioridad del tope) sale ahora del departamento del aviso en el estado. El desafío de Cloudflare
(`cf-mitigated`) se trata como el de AWS: no se salta, se para.

Desde el 29-nov se sabe que el sitemap nuevo se rehace una vez al día, de madrugada: el barrido de las 00:00 lee el
de la madrugada anterior. Para saber a qué hora, se mide lo atrasado que va (`frescura`: su id más alto frente a los
100 avisos con el cambio más reciente del portal, `rss-listings`) en el barrido y en el canal (al proponer y al
publicar), a distintas horas de la noche, y se anota en R2 (`estado/sitemap_frescura.json`).

    python -m src.sitemap_fincaraiz [--raiz arriendo] medir                  # cuántos hay que leer, sin leerlos
    python -m src.sitemap_fincaraiz frescura [--anotar --donde canal] [--ver] # lo atrasado que va el sitemap
    python -m src.sitemap_fincaraiz [--raiz arriendo] barrer [--pausa 0.4] [--minutos 240] [--guardar-pendientes]
"""
from __future__ import annotations

import argparse
import io
import json
import re
import time

import pandas as pd
import requests

from src.config import BASE_DIR
from src.fincaraiz_http import BASE, UA, _NEXT, aplanar, guardar_parquet, pedir
from src.scraper_http import carpetas, hoy

INDICE = f"{BASE}/sitemap.xml"
ARCHIVOS = "/sitemaps/fichas-"       # los archivos de avisos del índice (fichas-1 … fichas-6, 50.000 cada uno)
# La operación, en la URL del aviso (…/casa-en-venta-en-alcazares-bogota/1277484, …/casa-en-venta-bogota-torca/…,
# …/proyectos-vivienda/portus-352-apartamentos-en-venta-en-ciudad-los-alamos-cali/…); unos 400 no la llevan (p. ej.
# oficinas de coworking): solo entran si ya estaban activos en esa raíz
OPERACION = {"venta": re.compile(r"-en-venta(?:-|$)"), "arriendo": re.compile(r"-en-(?:arriendo|alquiler)(?:-|$)")}
ESTADO = {"venta": "estado/avisos.parquet", "arriendo": "estado_arriendo/avisos.parquet"}
PRIORITARIO = "valle del cauca"      # el departamento de Cali y su área, como va en el estado («Valle del cauca»)
RSS = f"{BASE}/rss-listings"          # los 100 avisos con el cambio más reciente, al minuto (en el robots.txt)
FRESCURA = "estado/sitemap_frescura.json"    # en R2: las mediciones de lo atrasado que va el sitemap
_URL = re.compile(r"<url>(.*?)</url>", re.S)
_LOC = re.compile(r"<loc>(.*?)</loc>")
_LASTMOD = re.compile(r"<lastmod>(.*?)</lastmod>")
_ID = re.compile(r"/(\d{6,})/?$")
# Los tipos del portal, como van en sus URLs (los mismos 15 que los archivos del sitemap). La cobertura se mide
# frente a la SUMA de lo que declara cada tipo: el contador general (`venta`, 185.611 el 20-nov) cuenta ~3.000 más que
# esa suma (182.591), entradas que no son avisos sueltos (probablemente unidades de proyectos). Medido el 20-nov: el
# sitemap trae el 100 % de la suma por tipos (182.570).
TIPOS = ["apartamentos", "apartaestudios", "bodegas", "cabanas", "casas", "casas-campestres", "casas-lotes",
         "consultorios", "edificios", "fincas", "habitaciones", "locales", "lotes", "oficinas", "parqueaderos"]


class Bloqueado(RuntimeError):
    """El portal pidió el desafío del cortafuegos: no se reintenta ni se sigue (no se salta)."""


def _get(sesion: requests.Session, url: str, reintentos: int = 3) -> requests.Response | None:
    """La página, o None si no existe (404/410). Bloqueado si el portal pide el desafío."""
    for intento in range(1, reintentos + 1):
        try:
            r = sesion.get(url, headers=UA, timeout=30)
        except requests.RequestException:
            if intento == reintentos:
                raise
            time.sleep(5 * intento)
            continue
        # El desafío del cortafuegos: AWS hasta el 27-nov, Cloudflare desde el 28-nov
        waf = r.headers.get("x-amzn-waf-action") or r.headers.get("cf-mitigated")
        if waf:
            raise Bloqueado(f"{r.status_code} {waf} en {url}")
        if r.status_code in (404, 410):
            return None
        if r.status_code >= 500 and intento < reintentos:
            time.sleep(5 * intento)
            continue
        r.raise_for_status()
        return r
    return None


# ── 1. El sitemap ────────────────────────────────────────────────────────────
def sitemaps(raiz: str, pausa: float, sesion: requests.Session | None = None,
             propios: set[str] | frozenset[str] = frozenset()) -> pd.DataFrame:
    """(id_inmueble, url, lastmod en UTC, archivo) de cada aviso del sitemap de `raiz`: los que llevan esa operación en
    la URL y, aunque lleven otra o ninguna, los de `propios` (los activos de esa raíz en el estado)."""
    sesion = sesion or requests.Session()
    indice = _get(sesion, INDICE)
    if indice is None:
        raise RuntimeError(f"No se pudo leer el índice del sitemap ({INDICE})")
    archivos = [u for u in _LOC.findall(indice.text) if ARCHIVOS in u]
    if not archivos:     # otro cambio de formato: mejor parar que dar a todos por ausentes
        raise RuntimeError(f"El índice del sitemap ({INDICE}) no trae archivos de avisos ({ARCHIVOS}…): ¿cambió?")
    filas, fallidos, id_max = [], [], [0]

    def leer(archivo: str) -> bool:
        try:
            r = _get(sesion, archivo)
        except Bloqueado:
            raise
        except Exception:  # noqa: BLE001
            r = None
        if r is None or "<urlset" not in r.text:
            return False
        nombre = archivo.rsplit("/", 1)[-1].removesuffix(".xml").removesuffix("-sitemap")
        for bloque in _URL.findall(r.text):
            loc, lm = _LOC.search(bloque), _LASTMOD.search(bloque)
            m = _ID.search(loc.group(1)) if loc else None
            if m:
                id_max[0] = max(id_max[0], int(m.group(1)))
            if m and (OPERACION[raiz].search(loc.group(1).rstrip("/").rsplit("/", 2)[-2]) or m.group(1) in propios):
                filas.append((m.group(1), loc.group(1), lm.group(1) if lm else None, nombre))
        return True

    for k, archivo in enumerate(archivos, 1):
        if not leer(archivo):
            fallidos.append(archivo)
        if k % 25 == 0:
            print(f"   sitemap {k}/{len(archivos)} · {len(filas):,} avisos", flush=True)
        time.sleep(pausa)
    # Un archivo que falta haría contar una ausencia a todos sus avisos (y, cinco días así, darlos de baja sin serlo):
    # se reintenta al final y, si sigue sin bajar, el barrido para. Mejor un día sin datos que bajas falsas.
    if fallidos:
        time.sleep(30)
        fallidos = [a for a in fallidos if not leer(a)]
    if fallidos:
        raise RuntimeError(f"{len(fallidos)} archivos del sitemap no se pudieron leer (p. ej. {fallidos[0]}): "
                           "no se sigue para no contar ausencias falsas")
    df = pd.DataFrame(filas, columns=["id_inmueble", "url", "lastmod", "archivo"])
    df["lastmod"] = pd.to_datetime(df["lastmod"], utc=True, errors="coerce", format="ISO8601")
    print(f"Sitemap de {raiz}: {len(archivos)} archivos · {len(df):,} avisos · {df['id_inmueble'].nunique():,} únicos")
    df = df.drop_duplicates("id_inmueble").reset_index(drop=True)
    df.attrs["id_max"] = id_max[0]      # de todo el sitemap (venta y arriendo): la medida de su frescura
    return df


def frescura(sesion: requests.Session | None = None, id_max: int | None = None) -> dict:
    """Lo atrasado que va el sitemap: su id más alto (`id_max`, o el del último archivo, que trae los más altos)
    frente a los 100 avisos con el cambio más reciente del portal (rss-listings). `fuera`: los de esos 100 que son
    más nuevos que el sitemap; si son casi todos, el sitemap es el de la madrugada anterior."""
    sesion = sesion or requests.Session()
    if id_max is None:
        indice = _get(sesion, INDICE)
        ultimo = [u for u in _LOC.findall(indice.text) if ARCHIVOS in u][-1]
        id_max = max(int(m.group(1)) for loc in _LOC.findall(_get(sesion, ultimo).text) if (m := _ID.search(loc)))
    ids = [int(m.group(1)) for enlace in re.findall(r"<link>(.*?)</link>", _get(sesion, RSS).text)
           if (m := _ID.search(enlace))]
    return {"hora": pd.Timestamp.now(tz="America/Bogota").strftime("%Y-%m-%d %H:%M"), "sitemap_id_max": id_max,
            "rss_id_max": max(ids, default=None), "rss": len(ids), "fuera": sum(i > id_max for i in ids)}


def frescura_txt(fr: dict) -> str:
    return (f"Frescura del sitemap ({fr['hora']} de Colombia): llega hasta el id {fr['sitemap_id_max']}; el portal va por "
            f"el {fr['rss_id_max']} y {fr['fuera']} de sus {fr['rss']} avisos más recientes aún no están")


def anotar_frescura(fr: dict) -> None:
    """Añade la medición a R2 (las últimas 300)."""
    from src import almacen
    s3, bucket = almacen._cliente()
    try:
        previas = json.loads(s3.get_object(Bucket=bucket, Key=FRESCURA)["Body"].read())
    except s3.exceptions.NoSuchKey:
        previas = []
    s3.put_object(Bucket=bucket, Key=FRESCURA, ContentType="application/json",
                  Body=json.dumps((previas + [fr])[-300:], ensure_ascii=False).encode())


# ── 2. Qué hay que leer ──────────────────────────────────────────────────────
def estado_y_columnas(raiz: str) -> tuple[pd.DataFrame, list[str]]:
    """El estado de ayer (R2) y las columnas del crudo (las del último scrape.parquet de esa raíz)."""
    import pyarrow.parquet as pq
    from src import almacen
    s3, bucket = almacen._cliente()
    estado = pd.read_parquet(io.BytesIO(s3.get_object(Bucket=bucket, Key=ESTADO[raiz])["Body"].read()))
    claves = sorted(o["Key"] for pagina in s3.get_paginator("list_objects_v2").paginate(
        Bucket=bucket, Prefix=f"raw/{raiz}_http/") for o in pagina.get("Contents", [])
        if o["Key"].endswith("/scrape.parquet"))
    columnas = pq.read_schema(io.BytesIO(s3.get_object(Bucket=bucket, Key=claves[-1])["Body"].read())).names
    estado["id_inmueble"] = estado["id_inmueble"].astype(str)
    return estado, columnas


def repartir(sm: pd.DataFrame, estado: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """leer: nuevos, cambiados desde que se vieron por última vez o que vuelven tras una baja; igual: los que se toman
    del estado tal cual; ausentes: activos en el estado que el sitemap ya no trae."""
    e = estado.set_index("id_inmueble")
    en_estado = sm["id_inmueble"].isin(e.index)
    visto = pd.to_datetime(sm["id_inmueble"].map(e["ultima_vez"]), errors="coerce").dt.tz_localize("UTC")
    activo = sm["id_inmueble"].map(e["estado_aviso"]).eq("activo")
    # Cambió el mismo día que se vio o después (desde el 28-nov el lastmod es solo la fecha: lo que cambió el día en que
    # se vio se vuelve a leer) o después de la última actualización que le leímos. Sin esto último, lo que cambia durante
    # el día no se leía: el sitemap se rehace de madrugada, después del barrido, así que llega dos noches más tarde, con
    # el aviso ya «visto» la víspera (17-dic: 35.612 activos de venta, el 19 %, y 18.585 de arriendo sin releer)
    leido = pd.to_datetime(sm["id_inmueble"].map(e["fecha_actualizacion"]), errors="coerce", utc=True, format="ISO8601")
    cambio = sm["lastmod"].isna() | (sm["lastmod"] >= visto) | (sm["lastmod"].dt.normalize() > leido.dt.normalize())
    leer = ~en_estado | ~activo | cambio
    activos = estado.loc[estado["estado_aviso"].eq("activo"), "id_inmueble"]
    return {"leer": sm[leer], "igual": sm[~leer],
            "ausentes": estado[estado["id_inmueble"].isin(set(activos) - set(sm["id_inmueble"]))]}


# ── Pendientes: lo que un barrido con tope no llegó a leer ────────────────────
def _clave_pendientes(raiz: str) -> str:
    return ESTADO[raiz].rsplit("/", 1)[0] + "/sitemap_pendientes.json"


def pendientes(raiz: str) -> set[str]:
    from src import almacen
    s3, bucket = almacen._cliente()
    try:
        return set(json.loads(s3.get_object(Bucket=bucket, Key=_clave_pendientes(raiz))["Body"].read())["ids"])
    except s3.exceptions.NoSuchKey:
        return set()


def guardar_pendientes(raiz: str, ids: set[str]) -> None:
    from src import almacen
    s3, bucket = almacen._cliente()
    s3.put_object(Bucket=bucket, Key=_clave_pendientes(raiz), ContentType="application/json",
                  Body=json.dumps({"fecha": hoy(), "ids": sorted(ids)}).encode())


def ordenar(partes: dict[str, pd.DataFrame], estado: pd.DataFrame, pend: set[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(leer, igual), con `leer` por prioridad: 0 nuevos, 1 vuelven tras una baja, 2 del Valle del Cauca, 3 el resto,
    y dentro de cada una el cambio más antiguo primero (nada se queda atrás para siempre). Los pendientes de otros días
    vuelven a `leer` aunque su lastmod ya sea anterior a la última vez que se vieron (se copiaron del estado)."""
    igual = partes["igual"]
    atras = igual["id_inmueble"].isin(pend)
    leer = pd.concat([partes["leer"], igual[atras]], ignore_index=True)
    e = estado.set_index("id_inmueble")
    en_estado = leer["id_inmueble"].isin(e.index)
    activo = leer["id_inmueble"].map(e["estado_aviso"]).eq("activo")
    prioridad = pd.Series(3, index=leer.index)
    prioridad[leer["id_inmueble"].map(e["departamento"]).astype(str).str.strip().str.lower().eq(PRIORITARIO)] = 2
    prioridad[en_estado & ~activo] = 1
    prioridad[~en_estado] = 0
    leer = (leer.assign(prioridad=prioridad, pendiente=leer["id_inmueble"].isin(pend))
            .sort_values(["prioridad", "lastmod"], na_position="first", kind="stable").reset_index(drop=True))
    return leer, igual[~atras]


def _resumen(leer: pd.DataFrame) -> str:
    n = leer["prioridad"].value_counts()
    return (f"nuevos {n.get(0, 0):,} · vuelven {n.get(1, 0):,} · Valle del Cauca {n.get(2, 0):,} · resto "
            f"{n.get(3, 0):,}; de ellos, pendientes de otros días {int(leer['pendiente'].sum()):,}")


def _activos(estado: pd.DataFrame) -> set[str]:
    return set(estado.loc[estado["estado_aviso"].eq("activo"), "id_inmueble"])


def medir(raiz: str, pausa: float) -> dict[str, pd.DataFrame]:
    estado, _ = estado_y_columnas(raiz)
    sm = sitemaps(raiz, pausa, propios=_activos(estado))
    partes = repartir(sm, estado)
    leer, igual = ordenar(partes, estado, pendientes(raiz))
    print(f"{raiz}: en el sitemap {len(sm):,} · leer {len(leer):,} ({_resumen(leer)}) · del estado {len(igual):,} · "
          f"activos ayer que ya no están {len(partes['ausentes']):,} "
          f"(de {estado['estado_aviso'].eq('activo').sum():,} activos)")
    return partes


# ── 3. El barrido del día ────────────────────────────────────────────────────
def ficha(sesion: requests.Session, url: str) -> dict | None:
    """El JSON del aviso (el mismo de los listados), o None si ya no está publicado."""
    r = _get(sesion, url)
    if r is None:
        return None
    m = _NEXT.search(r.text)
    if not m:
        return None
    d = (json.loads(m.group(1)).get("props") or {}).get("pageProps", {}).get("data")
    return d if d and d.get("active", True) and not d.get("deleted") else None


def barrer(raiz: str, pausa: float, max_fichas: int | None = None, minutos: float | None = None,
           guardar: bool = False) -> pd.DataFrame:
    """`minutos`: el tope de tiempo desde que empieza (sitemap incluido); `max_fichas`: como mucho N (pruebas). Lo que
    no se lee se toma del estado de ayer y, con `guardar`, queda en los pendientes de R2 para la noche siguiente."""
    trabajo, _ = carpetas(raiz)
    sesion = requests.Session()
    t0 = time.time()
    estado, columnas = estado_y_columnas(raiz)
    sm = sitemaps(raiz, pausa, sesion, propios=_activos(estado))
    try:                                # una medición que falla no frena el barrido
        fr = frescura(sesion, sm.attrs.get("id_max"))
        print(f"🕒 {frescura_txt(fr)}", flush=True)
        if guardar:
            anotar_frescura(fr | {"donde": f"barrido {raiz}"})
    except Exception as e:  # noqa: BLE001
        fr = None
        print(f"⚠️  No pude medir la frescura del sitemap ({type(e).__name__}: {e})", flush=True)
    partes = repartir(sm, estado)
    leer, igual_sm = ordenar(partes, estado, pendientes(raiz))
    print(f"A leer: {len(leer):,} avisos ({_resumen(leer)}) · del estado: {len(igual_sm):,}"
          + (f" · tope {minutos:.0f} min" if minutos else ""), flush=True)

    tope = min(len(leer), max_fichas or len(leer))
    limite = t0 + minutos * 60 if minutos else None
    hechos = tope
    filas, errores, idos, archivo_de = [], 0, 0, dict(zip(sm["id_inmueble"], sm["archivo"]))
    for k, a in enumerate(leer.head(tope).itertuples(), 1):
        if limite and time.time() > limite:
            hechos = k - 1
            break
        try:
            d = ficha(sesion, a.url)
        except Bloqueado:
            raise
        except Exception:  # noqa: BLE001 — un aviso caído no frena el resto (cuenta como error)
            errores += 1
            d = None
        if d is None:
            idos += 1
        else:
            filas.append(aplanar(d) | {"segmento": f"sitemap/{a.archivo}"})
        if k % 500 == 0:
            print(f"   {k:,}/{len(leer):,} leídos · {errores} errores · {(time.time() - t0) / 60:.0f} min", flush=True)
        time.sleep(pausa)

    # Lo que no dio tiempo a leer: los activos ayer, del estado (sin su cambio de hoy) y a pendientes; los nuevos y
    # los que volvían se dejan para mañana (siguen sin estar o inactivos, así que volverán a tocar)
    leidos, resto = leer.iloc[:hechos], leer.iloc[hechos:]
    activos = estado.loc[estado["estado_aviso"].eq("activo"), "id_inmueble"]
    atrasados = resto[resto["id_inmueble"].isin(activos)]
    if len(resto):
        print(f"⏱️  Tope: {len(leidos):,} leídos; quedan {len(resto):,} ({len(atrasados):,} se toman del estado de ayer "
              f"y quedan pendientes para mañana; {len(resto) - len(atrasados):,} nuevos o que vuelven, mañana)",
              flush=True)
    if guardar:
        try:
            guardar_pendientes(raiz, set(atrasados["id_inmueble"]))
        except Exception as e:  # noqa: BLE001 — que no se pierda el barrido; esos cambios se leerían cuando vuelvan a cambiar
            print(f"⚠️  No pude guardar los pendientes en R2 ({type(e).__name__}): {len(atrasados):,} cambios sin leer "
                  "no se volverán a pedir", flush=True)

    ids_igual = pd.concat([igual_sm["id_inmueble"], atrasados["id_inmueble"]], ignore_index=True)
    igual = estado.set_index("id_inmueble").loc[ids_igual].reset_index()
    igual["segmento"] = igual["id_inmueble"].map(archivo_de).map(lambda x: f"sitemap/{x}")
    df = pd.concat([pd.DataFrame(filas), igual[[c for c in columnas if c in igual.columns]]], ignore_index=True)
    df = df[[c for c in columnas if c in df.columns]]

    informe = (sm.assign(leido=sm["id_inmueble"].isin(df["id_inmueble"]))
               .groupby("archivo").agg(declarado=("id_inmueble", "size"), unicos=("leido", "sum")).reset_index()
               .rename(columns={"archivo": "segmento"}))
    informe["segmento"] = "sitemap/" + informe["segmento"]
    informe["paginas"] = informe["segmento"].map(
        pd.Series([f"sitemap/{x}" for x in leidos["archivo"]]).value_counts()).fillna(0).astype(int)
    informe["avisos"] = informe["unicos"]
    informe["errores"] = 0
    if errores:
        informe.loc[0, "errores"] = errores

    por_tipo = {}                                                     # la página 1 no pide el desafío
    for tipo in TIPOS:
        try:
            por_tipo[tipo] = int(pedir(sesion, f"{raiz}/{tipo}", 1)[1].get("total") or 0)
        except Exception:  # noqa: BLE001 — un tipo sin avisos en esa raíz (la ruta no existe) cuenta 0
            por_tipo[tipo] = 0
        time.sleep(pausa)
    nacional = sum(por_tipo.values())
    general = int(pedir(sesion, raiz, 1)[1].get("total") or 0)
    trabajo.mkdir(parents=True, exist_ok=True)
    for viejo in trabajo.glob("barrido_*.parquet"):                   # que juntar no mezcle otro barrido
        viejo.unlink()
    for viejo in trabajo.glob("informe_*.csv"):
        viejo.unlink()
    guardar_parquet(df, trabajo / "barrido_0.parquet")
    informe[["segmento", "declarado", "paginas", "avisos", "unicos", "errores"]].to_csv(trabajo / "informe_0.csv",
                                                                                        index=False)
    (trabajo / "nacional.json").write_text(json.dumps({"total_nacional": nacional, "por_tipo": por_tipo,
                                                       "contador_general": general, "fecha": hoy(), "fuente": "sitemap",
                                                       "pendientes": len(atrasados), "frescura": fr}))
    print(f"Sitemap {raiz}: {len(df):,} avisos ({len(filas):,} leídos, {len(igual):,} del estado, "
          f"{len(atrasados):,} de ellos pendientes) · {idos:,} ya no "
          f"publicados · {errores} errores · declarado por tipos {nacional:,} (contador general {general:,}) · "
          f"{(time.time() - t0) / 60:.1f} min")
    return df


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="FincaRaíz por su sitemap oficial de avisos")
    p.add_argument("--raiz", choices=tuple(OPERACION), default="venta")
    p.add_argument("--pausa", type=float, default=0.4, help="segundos entre peticiones (cortesía)")
    sub = p.add_subparsers(dest="accion", required=True)
    sub.add_parser("medir")
    fz = sub.add_parser("frescura", help="lo atrasado que va el sitemap frente a rss-listings")
    fz.add_argument("--anotar", action="store_true", help="añadir la medición a R2 (estado/sitemap_frescura.json)")
    fz.add_argument("--donde", default="a mano", help="quién mide (canal proponer, canal publicar…)")
    fz.add_argument("--ver", action="store_true", help="las mediciones anotadas en R2")
    b = sub.add_parser("barrer")
    b.add_argument("--max-fichas", type=int, help="leer como mucho N avisos (pruebas)")
    b.add_argument("--minutos", type=float, help="tope de tiempo: lo que no se lea, del estado de ayer y a pendientes")
    b.add_argument("--guardar-pendientes", action="store_true", help="dejar en R2 lo no leído (solo el CI)")
    a = p.parse_args()
    try:
        if a.accion == "medir":
            medir(a.raiz, a.pausa)
        elif a.accion == "frescura" and a.ver:
            from src import almacen
            s3, bucket = almacen._cliente()
            try:
                medidas = json.loads(s3.get_object(Bucket=bucket, Key=FRESCURA)["Body"].read())
            except s3.exceptions.NoSuchKey:
                medidas = []
                print("Aún no hay mediciones en R2")
            for x in medidas:
                print(f"{x['hora']}  {x.get('donde', ''):18}  sitemap {x['sitemap_id_max']} · portal {x['rss_id_max']} · "
                      f"fuera {x['fuera']}/{x['rss']}")
        elif a.accion == "frescura":
            fr = frescura()
            print(frescura_txt(fr))
            if a.anotar:
                anotar_frescura(fr | {"donde": a.donde})
        else:
            barrer(a.raiz, a.pausa, a.max_fichas, a.minutos, a.guardar_pendientes)
    except Bloqueado as e:
        raise SystemExit(f"❌ FincaRaíz pidió el desafío del cortafuegos también aquí: {e}. No se salta: parar.")
