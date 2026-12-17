"""
Estado + historia del mercado a partir de los barridos diarios (bloques E1/E2; arriendos en E3).

Cada barrido lee ~170.000 avisos, pero de un día a otro casi todo es igual. En vez de guardar una
copia diaria, se mantiene:

  avisos     estado/avisos.parquet                 1 fila por aviso que haya existido alguna vez:
                                                   datos más recientes + primera_vez, ultima_vez,
                                                   estado_aviso (activo | retirado), fecha_baja
  historial  estado/historial/fecha=AAAA-MM-DD.parquet   solo lo que cambió ese día (nunca se reescribe,
                                                   salvo la corrección única del 30-oct, ver abajo):
                                                   alta · descubierto · republicado · cambio_precio ·
                                                   cambio_administracion · cambio_descripcion ·
                                                   baja · reaparece · reactivado

Reglas:
  - Alta vs. descubierto: cada barrido ve ~93% del país y el ~7% que falta cambia de un día a otro.
    Un aviso que vemos por primera vez es "alta" solo si se publicó desde el barrido anterior; si
    ya estaba publicado, es "descubierto" (el 26-oct fueron 588 altas y 4.212 descubiertos).
  - Baja: el aviso falta en AUSENCIAS_PARA_BAJA (5) barridos seguidos. La fecha de baja es la del primer
    barrido en que faltó, así que esperar más no la cambia: solo la confirma más tarde. Las "reaparece"
    después de una baja miden cuántas bajas fueron falsas. Hasta el 4-nov eran 3 ausencias: cada día
    faltan ~4.500 avisos de venta que vuelven después, y del 25-oct al 4-nov 978 de ellos faltaron 3 días o
    más (bajas falsas; con 5, 130); en Metrocuadrado, 1.603 (con 5, 34).
  - Pausa de un anunciante: si hoy falta al menos PAUSA_PARTE de los activos de un anunciante (y al menos
    PAUSA_MIN_AVISOS avisos), queda en el resumen del día y el monitor lo dice. El 1-nov la inmobiliaria
    "CASAS CASAS" desapareció 3 días de Metrocuadrado con todo su catálogo y volvió el 4 (con 3 ausencias,
    1.267 bajas falsas; con 5, ninguna). Sus bajas no esperan más: probado del 25-oct al 4-nov, esperar 10
    días no evitaba ninguna baja falsa más y dejaba activos 10 días los ~6.000 arriendos que Alberto Álvarez
    retiró de verdad. Si aparecen pausas de más de 5 días, AUSENCIAS_PAUSA lo activa.
  - Reactivado: un aviso que el rescate del sistema viejo (src/rescatar.py) dejó como retirado, sin
    fecha de baja, y que el barrido vuelve a encontrar. No dice nada de la regla de bajas: va aparte
    para no inflar la tasa de "reaparece" (el 27-oct fueron 395, ninguno con baja del barrido).
  - Republicado: un aviso nuevo que es uno que faltó hoy (o que se retiró hace menos de
    REPUBLICADO_DIAS) vuelto a publicar con otro id: mismo anunciante y `codigo_anunciante`, uno a uno,
    tipo equivalente y área parecida. No cuenta como alta: hereda la `primera_vez` del viejo (los días en
    el mercado siguen contando) y el evento guarda el precio antes y después y, en `texto_antes`, el id
    viejo. El viejo queda retirado sin evento de baja y con `republicado_como` = el id nuevo. El 30-oct
    una inmobiliaria de Medellín republicó así ~9.000 avisos (BACKLOG E2); en un día normal son 10–50.
  - Protección: si el barrido no es completo, no se cuentan ausencias ese día (un grupo caído no debe
    generar miles de bajas falsas). Completo = cubre al menos el 90% de lo que declara el portal
    (`reporte.json`) y trae al menos el 80% de nuestros activos; sin reporte, el 90% de los activos.
    Hasta el 30-oct se comparaba solo con los activos, y una republicación masiva la dejaba saltando
    cada día (los avisos viejos nunca llegaban a baja porque no se contaban sus ausencias).
  - Barrido de solo unas zonas (`zonas` en `reporte.json`; Metrocuadrado desde el 27-nov, dep-cauca): las
    ausencias se cuentan solo en las ciudades vistas ese día en las que lo visto llega al 80% de sus activos
    (`_ciudades_zona`), si la zona está cubierta al 90%; el resto del país ni se ve ni falta.
  - Un aviso nuevo de un tipo que el estado no tenía (el barrido empezó a recorrer ese tipo) es "descubierto".
  - Cada fecha se procesa una sola vez y en orden.

Arriendos (`--raiz arriendo`): mismas reglas, con su propio estado (data/estado_arriendo/ y
estado_arriendo/ en R2). En arriendos, `precio` es el canon mensual.

Metrocuadrado (`--raiz m2_venta`, src/metrocuadrado_http.py): mismas reglas y estado propio
(data/estado_m2_venta/ y estado_m2_venta/ en R2). El portal no publica la fecha de publicación, así
que todo lo nuevo desde el barrido anterior cuenta como alta (con ~99% de cobertura, el ~1% variable
puede colarse como alta).

Ciencuadras (`--raiz cc_venta`, src/ciencuadras_http.py): mismas reglas y estado propio (data/estado_cc_venta/).
Sí publica la fecha. Los primeros días se carga por partes: sin cobertura completa no se cuentan ausencias.

Uso:
    python -m src.consolidar --fecha 2026-10-27 [--subir]   # un barrido (el CI, tras juntar)
    python -m src.consolidar --bajar                         # solo trae el estado de R2
    python -m src.consolidar --reconstruir                   # rehace todo con los barridos locales
    python -m src.consolidar --raiz arriendo …               # lo mismo para arriendos
    python -m src.consolidar --raiz arriendo --corregir-republicados 2026-10-30 --bajar --subir   # una vez
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from src.config import BASE_DIR
from src.fincaraiz_http import guardar_parquet
from src.scraper_http import RAICES, carpetas

RAICES_ESTADO = (*RAICES, "m2_venta", "cc_venta")   # Metrocuadrado y Ciencuadras (src/{metrocuadrado,ciencuadras}_http.py)


class Rutas(NamedTuple):
    raiz: str
    estado: Path
    avisos: Path
    historial: Path
    meta: Path
    r2: str             # prefijo en R2
    respaldo: str       # nombre del archivo en respaldos/{diario,mensual}/fecha=…/


def rutas(raiz: str = "venta") -> Rutas:
    """Venta conserva las rutas con que arrancó E1; arriendo usa el sufijo _arriendo."""
    sufijo = "" if raiz == "venta" else f"_{raiz}"
    estado = BASE_DIR / "data" / f"estado{sufijo}"
    return Rutas(raiz, estado, estado / "avisos.parquet", estado / "historial", estado / "meta.json",
                 f"estado{sufijo}", "avisos_http.parquet" if raiz == "venta" else f"{raiz}_http.parquet")


# Las de venta, como constantes (las usan src/rescatar.py y src/fuente_http.py)
ESTADO, AVISOS, HISTORIAL, META = rutas("venta")[1:5]
VIGILADOS = {"precio": "cambio_precio", "administracion": "cambio_administracion"}
AUSENCIAS_PARA_BAJA = 5
AUSENCIAS_PAUSA = AUSENCIAS_PARA_BAJA   # ausencias para los avisos de un anunciante en pausa (hoy, las mismas)
PAUSA_PARTE = 0.5               # parte de los activos de un anunciante que falta hoy para considerarlo en pausa
PAUSA_MIN_AVISOS = 50           # y cuántos avisos como mínimo (un anunciante chico puede faltar entero por azar)
MIN_COBERTURA_PORTAL = 0.90     # avisos únicos / total que declara el portal (reporte.json)
MIN_COBERTURA_RELATIVA = 0.90   # vistos / activos propios, cuando no hay reporte
PISO_RELATIVO = 0.80            # vistos / activos propios, aunque el portal diga que está completo
REPUBLICADO_DIAS = 14           # un aviso retirado hace menos que esto todavía puede volver republicado
TIPOS_EQUIVALENTES = {"Apartaestudio": "Apartamento"}
TEXTO_MIN, TEXTO_MAX = 60, 250  # letras de una descripción para reconocer por ella un aviso republicado: las que hacen
                                # falta y las que se comparan (el portal la corta, y no siempre en el mismo sitio)
# `estado` (sin sufijo) es el estado físico del inmueble ("Usado"…); el de control es `estado_aviso`
CONTROL = ["primera_vez", "ultima_vez", "estado_aviso", "fecha_baja", "ausencias", "primera_ausencia", "baja_dada"]


def ruta_barrido(fecha: str, raiz: str = "venta") -> Path:
    """El crudo del barrido de `fecha`: el que deja `scraper_http juntar` o el bajado de R2."""
    _, crudo = carpetas(raiz)
    for p in (crudo / fecha / f"{raiz}.parquet",
              BASE_DIR / "data" / "r2" / "raw" / f"{raiz}_http" / f"fecha={fecha}" / "scrape.parquet"):
        if p.exists():
            return p
    raise FileNotFoundError(f"No hay barrido local de {raiz} del {fecha}")


def fechas_locales(raiz: str = "venta") -> list[str]:
    _, crudo = carpetas(raiz)
    fechas = {p.parent.name for p in crudo.glob(f"*/{raiz}.parquet")}
    fechas |= {p.parent.name.split("=")[1] for p in
               (BASE_DIR / "data" / "r2" / "raw" / f"{raiz}_http").glob("fecha=*/scrape.parquet")}
    return sorted(fechas)


def _texto(s: pd.Series) -> pd.Series:
    """Normaliza espacios para que un cambio de formato no cuente como cambio de descripción."""
    return s.fillna("").astype(str).str.split().str.join(" ")


def _evento(fecha, ids, evento, antes=None, despues=None, texto_antes=None, fuente="barrido") -> pd.DataFrame:
    n = len(ids)
    return pd.DataFrame({
        "fecha": fecha, "id_inmueble": list(ids), "evento": evento,
        "valor_antes": antes if antes is not None else [np.nan] * n,
        "valor_despues": despues if despues is not None else [np.nan] * n,
        "texto_antes": texto_antes if texto_antes is not None else [None] * n,
        "fuente": fuente,       # barrido | scraper_viejo | foto_2025 (src/rescatar.py)
    })


def _reporte(fecha: str, raiz: str) -> dict:
    """El reporte.json del barrido (cobertura frente a lo que declara el portal, zonas…), o {} si no está."""
    try:
        reporte = ruta_barrido(fecha, raiz).parent / "reporte.json"
    except FileNotFoundError:
        return {}
    return json.loads(reporte.read_text()) if reporte.exists() else {}


def _cobertura(fecha: str, raiz: str) -> float | None:
    """Cobertura del barrido frente a lo que declara el portal (su reporte.json), si está."""
    return _reporte(fecha, raiz).get("cobertura")


def _ciudades_zona(previo: pd.DataFrame, hoy: pd.DataFrame) -> tuple[set[str], list[str]]:
    """Con un barrido de solo unas zonas (Metrocuadrado desde el 27-nov: dep-cauca, Valle del Cauca y Cauca), las
    ciudades en las que se cuentan ausencias: las vistas hoy en las que lo visto llega al PISO_RELATIVO de sus activos
    de ayer. Metrocuadrado no trae el departamento: una ciudad con el mismo nombre en otra parte del país (Restrepo, La
    Unión, San Pedro: 7–13 % el 28-nov) no llega y queda fuera, como la que hoy se vio a medias; sin bajas falsas allí.
    (ciudades que cuentan, las vistas que se quedan fuera)."""
    vistos = hoy["ciudad"].dropna().astype(str).value_counts()
    activos = previo.loc[previo["estado_aviso"].eq("activo"), "ciudad"].dropna().astype(str).value_counts()
    parte = vistos / activos.reindex(vistos.index).clip(lower=1).fillna(1)
    return set(parte.index[parte >= PISO_RELATIVO]), sorted(parte.index[parte < PISO_RELATIVO])


def _limpio(s: pd.Series) -> pd.Series:
    t = s.astype(str).str.strip()
    return t.where(s.notna() & ~t.isin(["", "0", "nan", "None"]))


def _letras(s: pd.Series) -> pd.Series:
    """Solo letras y números, sin tildes ni mayúsculas: para comparar descripciones."""
    t = s.fillna("").astype(str).str.lower().str.normalize("NFKD")
    return t.str.replace(r"[^a-z0-9]", "", regex=True)


def _republicaciones_por_texto(viejos: pd.DataFrame, nuevos: pd.DataFrame) -> pd.DataFrame:
    """Los pares (viejo, nuevo) de Metrocuadrado, que no trae el código de la inmobiliaria: mismo anunciante, misma
    descripción (≥ TEXTO_MIN letras), ciudad, tipo, área, habitaciones y baños, uno a uno. Medido del 18 al 26-nov, cuando
    el portal aún daba la ubicación: 146 pares, 136 de los 139 con coordenadas a menos de 300 m y uno a más de 1 km;
    contra avisos que seguían publicados (pares falsos por fuerza), 1 de cada ~5.800."""
    clave = ["anunciante_id", "_texto", "ciudad", "_tipo", "m2", "habitaciones", "banos"]

    def preparar(d: pd.DataFrame) -> pd.DataFrame:
        d = d.assign(_texto=_letras(d["descripcion"]).str[:TEXTO_MAX], _tipo=d["tipo"].replace(TIPOS_EQUIVALENTES),
                     **{c: pd.to_numeric(d[c], errors="coerce") for c in ("anunciante_id", "m2", "habitaciones", "banos")})
        d = d[d["_texto"].str.len().ge(TEXTO_MIN) & d["anunciante_id"].notna()]
        return d.fillna({"m2": -1, "habitaciones": -1, "banos": -1})

    def unicos(d: pd.DataFrame) -> pd.DataFrame:
        return d.loc[~d.duplicated(clave, keep=False), clave]
    quienes = pd.to_numeric(nuevos["anunciante_id"], errors="coerce").dropna().unique()
    viejos = viejos[pd.to_numeric(viejos["anunciante_id"], errors="coerce").isin(quienes)]
    v = preparar(viejos)
    if "ultima_vez" in v:           # si ya se había republicado antes, el que se vio por última vez más tarde
        v = v[v["ultima_vez"].astype(str).eq(v.groupby(clave)["ultima_vez"].transform("max").astype(str))]
    m = unicos(v).rename_axis("viejo").reset_index().merge(
        unicos(preparar(nuevos)).rename_axis("nuevo").reset_index(), on=clave)
    return m[["viejo", "nuevo"]].astype(str).reset_index(drop=True)


def republicaciones(viejos: pd.DataFrame, nuevos: pd.DataFrame) -> pd.DataFrame:
    """Pares (viejo, nuevo) de ids del mismo aviso vuelto a publicar: mismo anunciante y
    codigo_anunciante, uno a uno (un código repetido dentro del anunciante no sirve: hay quien usa el
    nombre del proyecto), tipo equivalente y área ±15% si las dos la tienen. El precio puede cambiar.
    Metrocuadrado no trae el código: por la descripción (_republicaciones_por_texto)."""
    vacio = pd.DataFrame({"viejo": pd.Series(dtype=str), "nuevo": pd.Series(dtype=str)})
    if "codigo_anunciante" not in nuevos or viejos.empty or nuevos.empty:
        return vacio
    if "portal" in nuevos and nuevos["portal"].eq("metrocuadrado").all():
        return _republicaciones_por_texto(viejos, nuevos)
    clave = ["anunciante_id", "_codigo"]

    def preparar(d: pd.DataFrame) -> pd.DataFrame:
        d = d.assign(_codigo=_limpio(d["codigo_anunciante"])).dropna(subset=clave)
        return d[~d.duplicated(clave, keep=False)]
    m = preparar(viejos).rename_axis("viejo").reset_index().merge(
        preparar(nuevos).rename_axis("nuevo").reset_index(), on=clave, suffixes=("_v", "_n"))
    if m.empty:
        return vacio
    tipo = m["tipo_v"].replace(TIPOS_EQUIVALENTES) == m["tipo_n"].replace(TIPOS_EQUIVALENTES)
    av, an = (pd.to_numeric(m[c], errors="coerce").where(lambda x: x > 0) for c in ("m2_v", "m2_n"))
    with np.errstate(all="ignore"):
        area = ~(np.abs(np.log(av / an)) > 0.15)                 # sin área no descarta
    return m.loc[tipo & area, ["viejo", "nuevo"]].reset_index(drop=True)


def _primer_dia_sin_ver(ultima_vez: pd.Series, barridos: list[str]) -> np.ndarray:
    """El primer barrido posterior a `ultima_vez`: el día en que el aviso dejó de estar."""
    b = np.array(sorted(barridos))
    i = np.searchsorted(b, ultima_vez.astype(str).to_numpy(), side="right")
    return np.where(i < len(b), b[np.minimum(i, len(b) - 1)], None)


def _anunciante(d: pd.DataFrame) -> pd.Series:
    """El nombre del anunciante de cada aviso (o su id si no hay nombre)."""
    nombre = d["anunciante"] if "anunciante" in d else pd.Series(None, index=d.index)
    ids = d["anunciante_id"] if "anunciante_id" in d else pd.Series(None, index=d.index)
    return nombre.where(nombre.notna(), ids.astype("string")).astype("string")


def _top(ids: pd.Index, datos: pd.DataFrame, catalogo: pd.Series, n: int = 3) -> list[dict]:
    """Los `n` anunciantes con más avisos en `ids`: cuántos, qué parte del total del día y qué parte de
    su catálogo (activos del día anterior). Lo muestra el monitor cuando salta un aviso."""
    if not len(ids):
        return []
    c = _anunciante(datos.loc[ids]).value_counts().head(n)
    return [{"anunciante": str(a), "n": int(k), "parte_dia": round(k / len(ids), 3),
             "parte_catalogo": round(k / catalogo[a], 3) if a in catalogo.index and catalogo[a] else None}
            for a, k in c.items()]


def _en_pausa(previo: pd.DataFrame, faltan: pd.Index) -> tuple[pd.Index, list[dict]]:
    """Avisos que faltan hoy de anunciantes que dejaron de verse casi enteros (PAUSA_PARTE y PAUSA_MIN_AVISOS),
    y esos anunciantes. Cuenta solo lo que falta desde hoy, para que cada pausa se avise una vez."""
    activos = previo[previo["estado_aviso"].eq("activo")]
    anun = _anunciante(activos)
    total = anun.value_counts()
    desde_hoy = faltan[pd.to_numeric(previo.loc[faltan, "ausencias"], errors="coerce").fillna(0).eq(0).to_numpy()]
    falta = anun.loc[activos.index.intersection(desde_hoy)].value_counts()
    parte = falta / total.reindex(falta.index)
    pausa = parte[(parte >= PAUSA_PARTE) & (falta >= PAUSA_MIN_AVISOS)].index
    ids = desde_hoy[anun.reindex(desde_hoy).isin(pausa).to_numpy()]
    return ids, [{"anunciante": str(a), "faltan": int(falta[a]), "activos": int(total[a]),
                  "parte_catalogo": round(float(parte[a]), 3)} for a in pausa]


class YaProcesado(ValueError):
    """El día ya está en el estado (un barrido relanzado): se avisa y no se aplica de nuevo."""


def cargar_estado(r: Rutas = rutas()) -> tuple[pd.DataFrame, dict]:
    if r.avisos.exists():
        return pd.read_parquet(r.avisos), json.loads(r.meta.read_text())
    return pd.DataFrame(), {"ultimo_barrido": None, "barridos": []}


def _historial_completo(r: Rutas) -> pd.DataFrame:
    """Todo el historial de la raíz, al día con R2 (solo baja lo que falta; ~130 KB por día). Solo para rellenar
    una vez. Sin claves de R2 (en local), el que haya en disco."""
    import os
    if os.environ.get("R2_BUCKET"):
        from src import almacen
        almacen.traer(f"{r.r2}/historial/", BASE_DIR / "data")
    partes = [pd.read_parquet(p, columns=["fecha", "id_inmueble", "evento"]) for p in sorted(r.historial.glob("fecha=*.parquet"))]
    h = pd.concat(partes, ignore_index=True) if partes else pd.DataFrame(columns=["fecha", "id_inmueble", "evento"])
    return h.assign(id_inmueble=h["id_inmueble"].astype(str), fecha=h["fecha"].astype(str))


def _rellenar_bajas_dadas(previo: pd.DataFrame, r: Rutas, desde: str | None) -> tuple[pd.Series, int]:
    """Una vez (14-nov): `baja_dada` (el día en que se registró la última baja de cada aviso) y cuántos de los que
    reaparecieron desde `desde` venían de una baja dada desde `desde` (las de la regla vigente), desde el historial."""
    h = _historial_completo(r)
    bajas = h[h["evento"] == "baja"].sort_values("fecha")
    dada = bajas.drop_duplicates("id_inmueble", keep="last").set_index("id_inmueble")["fecha"]
    con_baja = previo["estado_aviso"].eq("retirado") & previo["fecha_baja"].notna()
    n = 0
    if desde:
        b = bajas[bajas["fecha"] >= desde]
        for _, v in h[(h["evento"] == "reaparece") & (h["fecha"] >= desde)].iterrows():
            n += int(((b["id_inmueble"] == v["id_inmueble"]) & (b["fecha"] < v["fecha"])).any())
    return previo.index.to_series().map(dada).where(con_baja), n


def consolidar(fecha: str, raiz: str = "venta") -> dict:
    """Aplica el barrido de `fecha` sobre el estado y escribe el historial del día."""
    r = rutas(raiz)
    previo, meta = cargar_estado(r)
    if meta["ultimo_barrido"] and fecha <= meta["ultimo_barrido"]:
        raise YaProcesado(f"El {fecha} ya está procesado (último: {meta['ultimo_barrido']}). "
                         "Usa --reconstruir para rehacer desde cero.")

    reaparece_regla_previa = 0         # solo la primera vez con `baja_dada` (_rellenar_bajas_dadas)
    reporte, ciudades, fuera = {}, None, None   # zonas: las ciudades en las que se cuentan ausencias
    hoy = pd.read_parquet(ruta_barrido(fecha, raiz))
    hoy["id_inmueble"] = hoy["id_inmueble"].astype(str)
    hoy = hoy.drop_duplicates("id_inmueble").set_index("id_inmueble")
    eventos = []

    if previo.empty:
        estado = hoy.copy()
        estado["primera_vez"] = fecha
        # Primer barrido: no sabemos cuándo apareció cada aviso → todos "descubiertos"
        eventos.append(_evento(fecha, estado.index, "descubierto", despues=estado["precio"].to_numpy()))
        ausencias_contadas, cobertura, anunciantes = False, None, {}
    else:
        previo = previo.set_index("id_inmueble")
        if raiz == "m2_venta":                          # la ubicación, que el portal dejó de dar el 28-nov
            from src.metrocuadrado_http import conservar
            hoy = conservar(previo, hoy)
        if "baja_dada" not in previo:                   # estado anterior al 14-nov: se rellena una vez
            previo["baja_dada"], reaparece_regla_previa = _rellenar_bajas_dadas(previo, r, meta.get("acumulado_desde"))
        vistos = hoy.index
        nuevos = vistos.difference(previo.index)
        comunes = vistos.intersection(previo.index)
        faltan = previo.index.difference(vistos)

        # Republicados: avisos nuevos que son uno que hoy faltó (o se retiró hace poco) con otro id
        p = previo.loc[faltan]
        desde = (pd.Timestamp(fecha) - pd.Timedelta(days=REPUBLICADO_DIAS)).strftime("%Y-%m-%d")
        puede = p["estado_aviso"].eq("activo") | (p["fecha_baja"].notna() & (p["fecha_baja"].astype(str) >= desde))
        if "republicado_como" in p:
            puede &= p["republicado_como"].isna()
        rep = republicaciones(p[puede], hoy.loc[nuevos])
        nuevos = nuevos.difference(rep["nuevo"])
        eventos.append(_evento(fecha, rep["nuevo"], "republicado",
                               antes=pd.to_numeric(previo.loc[rep["viejo"], "precio"], errors="coerce").to_numpy(),
                               despues=pd.to_numeric(hoy.loc[rep["nuevo"], "precio"], errors="coerce").to_numpy(),
                               texto_antes=rep["viejo"].tolist()))

        # Altas (publicadas desde el barrido anterior), descubiertos (ya existían) y reapariciones
        publicado = hoy.loc[nuevos, "fecha_publicacion"].fillna("").astype(str)
        es_alta = (publicado >= meta["ultimo_barrido"]).to_numpy()
        if hoy["fecha_publicacion"].isna().all():      # el portal no la publica (Metrocuadrado)
            es_alta = np.ones(len(nuevos), dtype=bool)
        # Un tipo que el barrido no recorría (Metrocuadrado sumó lotes, locales… el 5-nov): lo de ese tipo ya
        # existía, así que es "descubierto" el primer día y no ~37.000 altas de golpe
        es_alta = es_alta & hoy.loc[nuevos, "tipo"].isin(previo["tipo"].dropna().unique()).to_numpy()
        for ids, nombre in ((nuevos[es_alta], "alta"), (nuevos[~es_alta], "descubierto")):
            eventos.append(_evento(fecha, ids, nombre, despues=hoy.loc[ids, "precio"].to_numpy()))
        volvieron = comunes[previo.loc[comunes, "estado_aviso"].eq("retirado").to_numpy()]
        de_barrido = previo.loc[volvieron, "fecha_baja"].notna().to_numpy()     # sin fecha: del rescate
        for ids, nombre in ((volvieron[de_barrido], "reaparece"), (volvieron[~de_barrido], "reactivado")):
            eventos.append(_evento(fecha, ids, nombre, despues=hoy.loc[ids, "precio"].to_numpy()))
        # La tasa de bajas falsas mide la regla vigente: solo cuentan las que vuelven de una baja dada con ella
        # (el 9-nov, en Metrocuadrado, volvían más de los que se habían retirado: eran bajas de la regla vieja)
        desde_regla = meta.get("acumulado_desde") if meta.get("regla_bajas") == {"ausencias_para_baja": AUSENCIAS_PARA_BAJA} else fecha
        dada = previo.loc[volvieron[de_barrido], "baja_dada"].astype(str)
        reaparece_regla = int((previo.loc[volvieron[de_barrido], "baja_dada"].notna() & (dada >= str(desde_regla))).sum())

        # Cambios en los campos vigilados (subidas y bajadas)
        for campo, nombre in VIGILADOS.items():
            a = pd.to_numeric(previo.loc[comunes, campo], errors="coerce")
            d = pd.to_numeric(hoy.loc[comunes, campo], errors="coerce")
            cambio = a.notna() & d.notna() & (a != d)
            ids = comunes[cambio.to_numpy()]
            eventos.append(_evento(fecha, ids, nombre, antes=a[cambio].to_numpy(), despues=d[cambio].to_numpy()))
        da, dd = _texto(previo.loc[comunes, "descripcion"]), _texto(hoy.loc[comunes, "descripcion"])
        cambio = (da != dd) & da.ne("") & dd.ne("")
        ids = comunes[cambio.to_numpy()]
        eventos.append(_evento(fecha, ids, "cambio_descripcion",
                               texto_antes=previo.loc[ids, "descripcion"].tolist()))

        # Estado nuevo: lo de hoy pisa los datos; los que faltan conservan su última versión
        activos_previos = previo["estado_aviso"].eq("activo").sum()
        reporte = _reporte(fecha, raiz)
        cobertura = reporte.get("cobertura")
        # Un barrido de solo unas zonas (reporte.json trae `zonas`): las ausencias, solo en sus ciudades bien vistas
        if reporte.get("zonas") and "ciudad" in previo and "ciudad" in hoy:
            ciudades, fuera = _ciudades_zona(previo, hoy)
            ausencias_contadas = cobertura is not None and cobertura >= MIN_COBERTURA_PORTAL and bool(ciudades)
        else:
            ausencias_contadas = (len(vistos) >= MIN_COBERTURA_RELATIVA * activos_previos if cobertura is None else
                                  cobertura >= MIN_COBERTURA_PORTAL and len(vistos) >= PISO_RELATIVO * activos_previos)
        estado = pd.concat([hoy, previo.loc[faltan, hoy.columns.intersection(previo.columns)]])
        estado["primera_vez"] = previo["primera_vez"].reindex(estado.index).fillna(fecha)
        estado.loc[rep["nuevo"], "primera_vez"] = previo.loc[rep["viejo"], "primera_vez"].to_numpy()   # hereda
        # Columnas que no vienen en el barrido (p. ej. `origen` de lo rescatado): se conservan
        for c in previo.columns.difference(hoy.columns).difference(CONTROL):
            estado[c] = previo[c].reindex(estado.index)
        for c in ("ultima_vez", "estado_aviso", "fecha_baja", "ausencias", "primera_ausencia", "baja_dada"):
            estado.loc[faltan, c] = previo.loc[faltan, c]

        f = faltan[previo.loc[faltan, "estado_aviso"].eq("activo").to_numpy()]      # activos que faltaron hoy
        f = f.difference(rep["viejo"])
        if ciudades is not None:        # barrido por zonas: lo de fuera de sus ciudades ni se vio ni falta
            f = f[previo.loc[f, "ciudad"].astype(str).isin(ciudades).to_numpy()]
        if len(rep):                    # el viejo se retira ya, sin baja, apuntando al id nuevo
            v = pd.Index(rep["viejo"])
            if "republicado_como" not in estado:
                estado["republicado_como"] = None
            estado.loc[v, "republicado_como"] = rep["nuevo"].to_numpy()
            activo = v[previo.loc[v, "estado_aviso"].eq("activo").to_numpy()]
            estado.loc[activo, "fecha_baja"] = _primer_dia_sin_ver(previo.loc[activo, "ultima_vez"],
                                                                   meta["barridos"] + [fecha])
            estado.loc[activo, "estado_aviso"] = "retirado"
        catalogo = _anunciante(previo[previo["estado_aviso"].eq("activo")]).value_counts()
        anunciantes = {"alta": _top(nuevos[es_alta], hoy, catalogo),
                       "republicado": _top(pd.Index(rep["nuevo"]), hoy, catalogo)}
        if ausencias_contadas and len(f):
            estado.loc[f, "ausencias"] = previo.loc[f, "ausencias"].fillna(0) + 1
            primera = estado.loc[f, "ausencias"].eq(1)
            estado.loc[f[primera.to_numpy()], "primera_ausencia"] = fecha
            en_pausa, anunciantes["pausa"] = _en_pausa(previo, f)
            necesarias = np.where(f.isin(en_pausa), AUSENCIAS_PAUSA, AUSENCIAS_PARA_BAJA)
            baja = f[estado.loc[f, "ausencias"].to_numpy() >= necesarias]
            anunciantes["baja"] = _top(baja, previo, catalogo)
            estado.loc[baja, "estado_aviso"] = "retirado"
            estado.loc[baja, "fecha_baja"] = estado.loc[baja, "primera_ausencia"]
            estado.loc[baja, "baja_dada"] = fecha
            eventos.append(_evento(fecha, baja, "baja", antes=pd.to_numeric(estado.loc[baja, "precio"]).to_numpy()))

    # Los vistos hoy quedan activos y con el contador en cero
    vistos = hoy.index
    estado.loc[vistos, "ultima_vez"] = fecha
    estado.loc[vistos, "estado_aviso"] = "activo"
    estado.loc[vistos, "fecha_baja"] = None
    estado.loc[vistos, "baja_dada"] = None
    estado.loc[vistos, "ausencias"] = 0
    estado.loc[vistos, "primera_ausencia"] = None

    con_datos = [e for e in eventos if len(e)]
    hist = pd.concat(con_datos, ignore_index=True) if con_datos else _evento(fecha, [], "sin_cambios")
    r.historial.mkdir(parents=True, exist_ok=True)
    from src.almacen import COMPRESION
    guardar_parquet(estado.reset_index().rename(columns={"index": "id_inmueble"}), r.avisos, compression=COMPRESION)
    guardar_parquet(hist, r.historial / f"fecha={fecha}.parquet", compression=COMPRESION)

    cp = hist[hist["evento"] == "cambio_precio"]
    resumen = {"raiz": raiz, "fecha": fecha, "vistos": len(vistos), "avisos_total": len(estado),
               "activos": int(estado["estado_aviso"].eq("activo").sum()),
               "retirados": int(estado["estado_aviso"].eq("retirado").sum()),
               "ausencias_contadas": bool(ausencias_contadas), "cobertura_portal": cobertura,
               **({"zonas": reporte["zonas"], "ciudades_con_ausencias": len(ciudades), "ciudades_fuera": fuera}
                  if ciudades is not None else {}),
               "precio_baja": int((cp["valor_despues"] < cp["valor_antes"]).sum()),
               "precio_sube": int((cp["valor_despues"] > cp["valor_antes"]).sum()),
               **hist["evento"].value_counts().to_dict(), "anunciantes": anunciantes}
    if not previo.empty:
        resumen["reaparece_regla"] = reaparece_regla
    # El monitor (src/monitor.py) lee el resumen del día y el acumulado: la tasa de "reaparece"
    # sobre las bajas dice si la regla de ausencias está bien calibrada
    # El acumulado vuelve a cero cuando cambia la regla de bajas, para medir solo la regla vigente
    regla = {"ausencias_para_baja": AUSENCIAS_PARA_BAJA}
    nueva = meta.get("regla_bajas") != regla
    acumulado = {} if nueva else meta.get("acumulado", {})
    if not nueva and "reaparece_regla" not in acumulado:      # una vez: lo que llevaba la regla vigente hasta ayer
        acumulado["reaparece_regla"] = reaparece_regla_previa
    for ev in ("alta", "baja", "reaparece", "republicado", "reaparece_regla"):
        acumulado[ev] = acumulado.get(ev, 0) + int(resumen.get(ev, 0))
    meta = meta | {"ultimo_barrido": fecha, "barridos": meta["barridos"] + [fecha],
                   "ultimo_resumen": resumen, "acumulado": acumulado, "regla_bajas": regla,
                   "acumulado_desde": fecha if nueva else meta.get("acumulado_desde")}
    r.meta.write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(json.dumps(resumen, ensure_ascii=False))
    return resumen


def subir(fecha: str, raiz: str = "venta") -> None:
    """avisos (+ respaldo diario y, el día 1, mensual), historial del día y meta a R2. Hasta el 4-nov-2026 el
    respaldo largo era semanal (cada lunes, ~120 MB de los tres estados: ~6 GB al año); mensual, ~1,5 GB."""
    from src import almacen
    r = rutas(raiz)
    almacen.subir_archivo(r.avisos, f"{r.r2}/avisos.parquet")
    almacen.subir_archivo(r.meta, f"{r.r2}/meta.json")
    almacen.subir_archivo(r.historial / f"fecha={fecha}.parquet", f"{r.r2}/historial/fecha={fecha}.parquet")
    almacen.subir_archivo(r.avisos, f"respaldos/diario/fecha={fecha}/{r.respaldo}")
    if pd.Timestamp(fecha).day == 1:
        almacen.subir_archivo(r.avisos, f"respaldos/mensual/fecha={fecha}/{r.respaldo}")


def bajar(raiz: str = "venta") -> None:
    """Trae de R2 el estado actual (si existe) para continuar desde ahí."""
    from src import almacen
    r = rutas(raiz)
    destino = BASE_DIR / "data" / "_r2tmp"
    almacen.traer(f"{r.r2}/avisos.parquet", destino)
    almacen.traer(f"{r.r2}/meta.json", destino)
    tmp = destino / r.r2
    if (tmp / "avisos.parquet").exists():
        r.estado.mkdir(parents=True, exist_ok=True)
        (tmp / "avisos.parquet").replace(r.avisos)
        (tmp / "meta.json").replace(r.meta)


def reconstruir(raiz: str = "venta") -> None:
    """Rehace avisos + historial desde cero con todos los barridos que haya en disco."""
    r = rutas(raiz)
    for p in [r.avisos, r.meta, *r.historial.glob("*.parquet")]:
        p.unlink(missing_ok=True)
    for fecha in fechas_locales(raiz):
        consolidar(fecha, raiz)


def corregir_republicados(desde: str, raiz: str = "venta", bajar_r2: bool = False, subir_r2: bool = False) -> dict:
    """Corrección única (BACKLOG E2): aplica la regla de republicados a lo consolidado desde `desde` con el
    código anterior (el 30-oct, ~9.000 avisos de una inmobiliaria con id nuevo). Las altas de los ids nuevos
    pasan a `republicado`, las bajas de los viejos salen del historial y el estado queda como si la regla
    hubiera estado. Además, los activos que no se ven desde `desde` reciben las ausencias que la protección
    no les contó (en arriendo saltó por la republicación): el próximo barrido les da la baja con su fecha
    real. Antes copia lo que toca a <estado>/respaldo_republicados/ (y a R2 con `subir_r2`)."""
    import shutil
    from src import almacen
    r = rutas(raiz)
    if bajar_r2:
        bajar(raiz)
        tmp = BASE_DIR / "data" / "_r2tmp"
        almacen.traer(f"{r.r2}/historial/", tmp)
        r.historial.mkdir(parents=True, exist_ok=True)
        for h in (tmp / r.r2 / "historial").glob("fecha=*.parquet"):
            h.replace(r.historial / h.name)
    estado, meta = cargar_estado(r)
    if any(c["que"] == "republicados" and c["desde"] == desde for c in meta.get("correcciones", [])):
        raise ValueError(f"La corrección de republicados desde el {desde} ya está hecha en {raiz}.")
    e = estado.set_index("id_inmueble")
    antes = (pd.Timestamp(desde) - pd.Timedelta(days=REPUBLICADO_DIAS)).strftime("%Y-%m-%d")
    archivos = [r.historial / f"fecha={d}.parquet" for d in meta["barridos"] if d >= antes]   # bajas de los viejos
    respaldo = r.estado / "respaldo_republicados"
    respaldo.mkdir(exist_ok=True)
    for p in [r.avisos, r.meta, *archivos]:
        shutil.copy(p, respaldo / p.name)

    # Pares, con la misma ventana que consolidar: nuevos desde `desde`, viejos que dejaron de verse en los
    # REPUBLICADO_DIAS anteriores al nuevo
    fuera = pd.Series(_primer_dia_sin_ver(e["ultima_vez"], meta["barridos"]), index=e.index)
    ya = e["republicado_como"].notna() if "republicado_como" in e else pd.Series(False, index=e.index)
    viejos = e[fuera.notna() & (fuera.fillna("") >= antes) & ~ya]
    nuevos = e[(e["primera_vez"].astype(str) >= desde) & ~e.index.isin(e.get("republicado_como", pd.Series()).dropna())]
    pares = []
    for dia, del_dia in nuevos.groupby(nuevos["primera_vez"].astype(str)):      # día a día, como consolidar
        desde_v = (pd.Timestamp(dia) - pd.Timedelta(days=REPUBLICADO_DIAS)).strftime("%Y-%m-%d")
        usados = {x for q in pares for x in q["viejo"]}
        pares.append(republicaciones(viejos[fuera.loc[viejos.index].between(desde_v, dia) & ~viejos.index.isin(usados)],
                                     del_dia))
    rep = pd.concat(pares, ignore_index=True) if pares else republicaciones(viejos, nuevos)
    v, n = pd.Index(rep["viejo"]), pd.Index(rep["nuevo"])

    for q in pares:                     # en orden: el que se republicó varias veces hereda la fecha del primero
        e.loc[q["nuevo"], "primera_vez"] = e.loc[q["viejo"], "primera_vez"].to_numpy()
    if "republicado_como" not in e:
        e["republicado_como"] = None
    e.loc[v, "republicado_como"] = n.to_numpy()
    activo = v[e.loc[v, "estado_aviso"].eq("activo").to_numpy()]
    e.loc[activo, "fecha_baja"] = fuera.loc[activo].to_numpy()
    e.loc[activo, "estado_aviso"] = "retirado"
    # Ausencias que no se contaron (protección): los días de barrido desde que dejó de verse. En Metrocuadrado no: fuera
    # del Valle del Cauca no se barre desde el 27-nov, y faltar no es ausencia
    sin = e.index[e["estado_aviso"].eq("activo") & fuera.notna() & (fuera.fillna("") >= antes) & (raiz != "m2_venta")]
    b = np.array(sorted(meta["barridos"]))
    e.loc[sin, "primera_ausencia"] = fuera.loc[sin].to_numpy()
    e.loc[sin, "ausencias"] = len(b) - np.searchsorted(b, fuera.loc[sin].to_numpy())

    # Historial: altas/descubiertos de los nuevos → republicado; bajas de los viejos, fuera
    precio_viejo = pd.to_numeric(e.loc[v, "precio"], errors="coerce").set_axis(n)
    viejo_de = pd.Series(v, index=n)
    cambios = {"alta": 0, "baja": 0}
    for p in archivos:
        h = pd.read_parquet(p)
        h["id_inmueble"] = h["id_inmueble"].astype(str)
        es_nuevo = h["id_inmueble"].isin(n) & h["evento"].isin(["alta", "descubierto"])
        es_baja = h["id_inmueble"].isin(v) & h["evento"].eq("baja")
        if not (es_nuevo.any() or es_baja.any()):
            continue
        cambios["alta"] += int((es_nuevo & h["evento"].eq("alta")).sum())
        cambios["baja"] += int(es_baja.sum())
        ids = h.loc[es_nuevo, "id_inmueble"]
        h.loc[es_nuevo, "valor_antes"] = precio_viejo.loc[ids].to_numpy()
        h.loc[es_nuevo, "texto_antes"] = viejo_de.loc[ids].to_numpy()
        h.loc[es_nuevo, "evento"] = "republicado"
        h = h[~es_baja]
        guardar_parquet(h, p, compression=almacen.COMPRESION)

    acu = meta.get("acumulado", {})
    acu["alta"] = acu.get("alta", 0) - cambios["alta"]
    acu["baja"] = acu.get("baja", 0) - cambios["baja"]
    acu["republicado"] = acu.get("republicado", 0) + len(rep)
    meta["acumulado"] = acu
    meta.setdefault("correcciones", []).append(
        {"que": "republicados", "desde": desde, "hecha": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d"),
         "pares": len(rep), "altas_a_republicado": cambios["alta"], "bajas_quitadas": cambios["baja"],
         "ausencias_repuestas": len(sin)})
    guardar_parquet(e.reset_index().rename(columns={"index": "id_inmueble"}), r.avisos, compression=almacen.COMPRESION)
    r.meta.write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(json.dumps(meta["correcciones"][-1], ensure_ascii=False))
    if subir_r2:
        hoy = meta["correcciones"][-1]["hecha"]
        for p in respaldo.iterdir():
            almacen.subir_archivo(p, f"respaldos/correcciones/fecha={hoy}/{r.r2}/{p.name}")
        almacen.subir_archivo(r.avisos, f"{r.r2}/avisos.parquet")
        almacen.subir_archivo(r.meta, f"{r.r2}/meta.json")
        for p in archivos:
            almacen.subir_archivo(p, f"{r.r2}/historial/{p.name}")
    return meta["correcciones"][-1]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Estado + historia del mercado desde los barridos")
    p.add_argument("--fecha", help="fecha del barrido a aplicar (AAAA-MM-DD)")
    p.add_argument("--reconstruir", action="store_true", help="rehace todo con los barridos locales")
    p.add_argument("--bajar", action="store_true", help="trae el estado actual de R2 antes de aplicar")
    p.add_argument("--subir", action="store_true", help="sube el estado y el historial del día a R2")
    p.add_argument("--raiz", choices=RAICES_ESTADO, default="venta", help="venta, arriendo, m2_venta o cc_venta")
    p.add_argument("--corregir-republicados", metavar="DESDE",
                   help="corrección única: aplica la regla de republicados a lo consolidado desde DESDE")
    a = p.parse_args()
    if a.corregir_republicados:
        corregir_republicados(a.corregir_republicados, a.raiz, a.bajar, a.subir)
    elif a.reconstruir:
        reconstruir(a.raiz)
    else:
        if a.bajar:
            bajar(a.raiz)
        if not a.fecha:
            if not a.bajar:
                p.error("falta --fecha (o --bajar / --reconstruir)")
        else:
            try:
                consolidar(a.fecha, a.raiz)
            except YaProcesado as e:                 # p. ej. barrido relanzado el mismo día; cualquier otro error
                                                      # hace fallar el paso (el 5-nov uno se coló como este y el día
                                                      # no se aplicó sin que nada fallara)
                print(f"⚠️  {e} No se aplica de nuevo.")
            else:
                if a.subir:
                    subir(a.fecha, a.raiz)
