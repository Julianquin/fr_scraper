"""
Barrido diario de Metrocuadrado por HTTP (bloque E8): inmuebles en venta de todo el país (vivienda y, desde
el 5-nov-2026, lotes, locales, oficinas, bodegas, fincas y consultorios: ~37.000 avisos más). Corre DESPUÉS
de los de FincaRaíz y no toca nada de ellos: escribe solo su propio crudo y su propio estado.
SOLO páginas públicas de listado, con pausas de cortesía; nada de APIs internas. El robots.txt permite
/venta/ y prohíbe /detail/: no se visita el detalle.

Lo que hay (exploración del 27-oct-2026):
  - Los avisos vienen en el HTML (Next.js, bloques `self.__next_f.push`) dentro de `initialResults`:
    totalHits (total del filtro) y los primeros ~50 resultados (+ algunos destacados).
  - La paginación (?from=50…) NO la resuelve el servidor: cada URL entrega solo su primera página.
  - Filtros públicos en la RUTA (los de ?query no los aplica el servidor), combinables y en cualquier orden:
    /{tipo}/venta/{ciudad | dep-departamento}/{barrio}/{n}-habitaciones/{n}-banos/estrato-{e}/{n}-millones/
  - `{n}-millones` filtra «hasta n millones» Y ORDENA POR PRECIO DE MAYOR A MENOR: cada página trae los 50
    más caros bajo el techo. Bajando el techo se recorre todo (la caminata).
  - `dep-…` busca el departamento por coincidencia de texto: "cauca" incluye Valle del Cauca, "santander"
    incluye Norte de Santander y "cundinamarca" incluye Bogotá. Con DEPARTAMENTOS (sin los repetidos) la
    suma da exacto el total nacional (92.199 apartamentos el 27-oct).
  - Si un filtro deja 0 resultados, el servidor lo relaja y muestra un total grande SIN avisos: es un
    segmento vacío, no uno incompleto.
  - No hay fecha de publicación: consolidar cuenta como alta lo que aparece desde el barrido anterior.
  - Trae el teléfono y el WhatsApp del anunciante: NO se guardan (`aplanar` no los toma).

Cómo se recorre: el país se parte en unidades tipo × departamento (en vivienda, los departamentos grandes,
además, por habitaciones). Cada unidad se camina por precio: el techo baja al precio más bajo de cada página. Cuando
más de 50 avisos caen en el mismo escalón de un millón (p. ej. 250 millones justos), ese escalón se parte
por habitaciones, baños y estrato (EMPATES; en los demás tipos, sin habitaciones, solo por estrato:
EMPATES_OTROS); lo que no se resuelve ni así queda en `sin_resolver`.
Cali, 27-oct: 99,2% de cobertura en 496 páginas (~3,5 s por página con la pausa).

Tres pasos, como el barrido de FincaRaíz (en el CI, .github/workflows/metrocuadrado.yml):
    python -m src.metrocuadrado_http plan --grupos 4        # totales → unidades repartidas en grupos
    python -m src.metrocuadrado_http barrer --grupo 0       # camina las unidades de un grupo
    python -m src.metrocuadrado_http juntar [--subir]       # une, deduplica, mide cobertura, sube a R2

Archivos de trabajo en data/http_m2_venta/ y crudo en data/raw_http_m2_venta/<fecha>/m2_venta.parquet
(en R2: raw/m2_venta_http/fecha=<fecha>/scrape.parquet y reporte.json). El estado (altas, bajas,
cambios de precio) lo lleva src/consolidar.py con --raiz m2_venta.
"""
from __future__ import annotations
import argparse
import json
import math
import re
import time
from pathlib import Path
from statistics import median

import numpy as np
import pandas as pd
import requests

from src.fincaraiz_http import NUMERICOS, UA, guardar_parquet
from src.scraper_http import carpetas, hoy

RAIZ = "m2_venta"
BASE = "https://www.metrocuadrado.com"
POR_PAGINA = 50
VIVIENDA = {"apartamentos": "Apartamento", "casas": "Casa"}   # lo que usan la alerta, el modelo y los informes
OTROS = {"lotes": "Lote", "locales": "Local", "oficinas": "Oficina", "bodegas": "Bodega", "fincas": "Finca",
         "consultorios": "Consultorio"}                        # desde el 5-nov; el mapa interactivo los muestra
TIPOS = VIVIENDA | OTROS
NOMBRES = {"Local Comercial": "Local"}                         # el nombre del tipo, como en FincaRaíz
DEPARTAMENTOS = ["amazonas", "antioquia", "arauca", "atlantico", "bolivar", "boyaca", "caldas", "caqueta",
                 "casanare", "cauca", "cesar", "choco", "cordoba", "cundinamarca", "guainia", "guaviare", "huila",
                 "la-guajira", "magdalena", "meta", "narino", "putumayo", "quindio", "risaralda", "san-andres",
                 "santander", "sucre", "tolima", "vaupes", "vichada"]
GRANDE = 3_000            # una unidad con más avisos se parte por habitaciones (para repartir mejor los grupos)
HABITACIONES = [1, 2, 3, 4, 5]                               # «5-habitaciones» incluye 5 o más
TECHO = 100_000                                              # millones: el primer techo, sobre cualquier aviso
EMPATES = (("{}-habitaciones", HABITACIONES), ("{}-banos", [1, 2, 3, 4, 5]), ("estrato-{}", [1, 2, 3, 4, 5, 6]))
EMPATES_OTROS = (("estrato-{}", [1, 2, 3, 4, 5, 6]),)        # lotes, locales…: sin habitaciones ni baños
_BLOQUE = re.compile(r'self\.__next_f\.push\(\[1,"(.*?)"\]\)</script>', re.S)


def ruta(tipo: str, zona: str = "", *filtros: str) -> str:
    """URL pública de listado: ruta("apartamentos", "dep-antioquia", "3-habitaciones", "250-millones")."""
    return "/" + "/".join(p for p in [tipo, "venta", zona, *filtros] if p) + "/"


def _objeto(payload: str, clave: str) -> dict | None:
    """El objeto JSON que sigue a `"clave":` dentro del payload."""
    k = payload.find(f'"{clave}"')
    if k < 0:
        return None
    return json.JSONDecoder().raw_decode(payload, payload.find("{", k))[0]   # respeta llaves dentro de textos


# Desde el 27-nov el portal responde 429 («Too Many Requests») si se le pide muy seguido (el plan, a ~45 páginas por
# minuto, lo recibió en menos de un minuto, también desde otra IP): se respeta, esperando lo que diga (Retry-After) o
# estos segundos, y si aun así sigue, se para (Limitado). No se salta: es el portal pidiendo ir más despacio.
ESPERAS_429 = (30, 60, 120, 240, 480)
# Medido el 27-nov con el plan a ~18 páginas por minuto: cada ~14 páginas pide esperar 15–17 s (un límite de ~15 por
# minuto) y, hacia la consulta 150–170, 15 min o más (también a ~12 por minuto, en GitHub): parece haber además un cupo
# más largo. A 7 s (sin un solo 429 en 174 consultas) volvió a llegar en la ~175: no depende del ritmo sino de cuántas
# se hacen, unas 175 por IP cada ~30–60 min. Todo el país (~9.100 páginas al día) ya no cabe: desde el 27-nov se barre
# cada noche solo lo que usa el producto, `dep-cauca` (el portal junta ahí Valle del Cauca y Cauca: ~13.000 avisos,
# ~680 páginas, ~170 por grupo), a 10 s entre peticiones. El resto del país conserva lo último que se vio
# (consolidar no cuenta ausencias si se ve mucho menos que lo activo: no hay retiradas falsas).
INTERVALO = 10.0
ESPERA_MAX = 900                     # el plan la baja: mejor rendirse pronto y usar el último plan bueno
_ULTIMA = [0.0]                      # cuándo salió la última petición (time.monotonic)


class Limitado(RuntimeError):
    """El portal siguió respondiendo 429 tras todas las esperas."""


def _espera_429(r: requests.Response, k: int) -> int:
    try:
        return min(max(int(r.headers.get("Retry-After", "")), 1), ESPERA_MAX)
    except ValueError:
        return min(ESPERAS_429[k], ESPERA_MAX)


def pedir(sesion: requests.Session, ruta_url: str, reintentos: int = 3) -> tuple[int, list[dict]]:
    """(total del filtro, avisos de la primera página) de una URL pública de listado."""
    intento, limites = 1, 0
    while True:
        try:
            if (falta := INTERVALO - (time.monotonic() - _ULTIMA[0])) > 0:
                time.sleep(falta)
            _ULTIMA[0] = time.monotonic()
            r = sesion.get(BASE + ruta_url, headers=UA, timeout=60)
            if r.status_code == 429:
                if limites == len(ESPERAS_429):
                    raise Limitado(f"429 tras {limites} esperas en {ruta_url}")
                espera = _espera_429(r, limites)
                limites += 1
                print(f"   ⏳ 429 (el portal pide ir más despacio): espero {espera} s", flush=True)
                time.sleep(espera)
                continue
            r.raise_for_status()
            payload = "".join(json.loads('"' + p + '"') for p in _BLOQUE.findall(r.text))
            d = _objeto(payload, "initialResults")
            if d is None:
                raise ValueError(f"Sin resultados en {ruta_url}")
            return int(d.get("totalHits") or 0), d.get("results") or []
        except (requests.RequestException, ValueError):
            if intento == reintentos:
                raise
            time.sleep(5 * intento)
            intento += 1


def _caracteristicas(a: dict) -> dict[str, str]:
    out = {}
    for f in a.get("featured") or []:
        k, _, v = f.strip().partition(":")
        out[k.strip()] = v.strip()
    return out


def ubicacion(a: dict) -> tuple[float | None, float | None, str | None]:
    """(latitud, longitud, origen) de un aviso. Hasta el 27-nov el portal daba las del inmueble (`localizacion`:
    'aviso'). Desde el 28-nov da solo los sitios que tiene cerca (`geopoints`: una parada, un supermercado…): la
    mediana de esos puntos lo sitúa a ~160 m (3 de cada 4, a menos de 340; 249 avisos con ubicación conocida, 16-dic):
    'cercana'. Con menos de 3 sitios, sin ubicación (irá a su barrio: zonas.corregir_ubicacion)."""
    loc = a.get("localizacion") or {}
    try:
        lat, lon = float(loc.get("lat") or 0), float(loc.get("lon") or 0)
        if lat and lon:
            return lat, lon, "aviso"
        puntos = [(float(p["latitude"]), float(p["longitude"])) for p in a.get("geopoints") or []
                  if p.get("latitude") and p.get("longitude")]
    except (TypeError, ValueError):
        return None, None, None
    if len(puntos) < 3:
        return None, None, None
    return median(p[0] for p in puntos), median(p[1] for p in puntos), "cercana"


def aplanar(a: dict) -> dict:
    """Un aviso de Metrocuadrado → el esquema del barrido de FincaRaíz (+ `portal`, `tipo_anunciante`,
    `antiguedad_texto`). Sin teléfonos ni WhatsApp."""
    c = _caracteristicas(a)
    datos = a.get("data") or {}
    lat, lon, origen = ubicacion(a)
    etiquetas = [e for e in (a.get("mestadoinmueble"), "Proyecto" if a.get("mnombreproyecto") or a.get("badge") else None,
                             a.get("tipovivienda")) if e]
    fila = {
        "id_inmueble": str(a.get("midinmueble")),
        "url": BASE + (a.get("link") or ""),
        "tipo": NOMBRES.get((a.get("mtipoinmueble") or {}).get("nombre"), (a.get("mtipoinmueble") or {}).get("nombre")),
        "precio": a.get("mvalorventa"),
        "administracion": datos.get("mvaloradministracion"),
        "fecha_publicacion": None,
        "fecha_actualizacion": None,
        "habitaciones": a.get("mnrocuartos"),
        "banos": a.get("mnrobanos"),
        "parqueaderos": a.get("mnrogarajes"),
        "m2": a.get("marea"),
        "m2_construido": a.get("mareac"),
        "m2_terreno": c.get("areaLote"),
        "estrato": a.get("estrato"),
        "piso": c.get("nroPiso"),
        "antiguedad": None,
        "estado": a.get("mestadoinmueble"),
        "latitud": lat,
        "longitud": lon,
        "departamento": None,
        "ciudad": (a.get("mciudad") or {}).get("nombre"),
        "localidad": None,
        "comuna": None,
        "zona": (a.get("mzona") or {}).get("nombre"),
        "barrio": (a.get("mnombrecomunbarrio") or a.get("mbarrio") or "").strip() or None,
        "direccion": None,
        "anunciante": datos.get("mnombrevisitor"),
        "anunciante_id": a.get("midempresa"),
        "codigo_anunciante": None,
        "destacado": 1 if a.get("badge") else 0,
        "etiquetas": json.dumps(etiquetas, ensure_ascii=False),
        "amenidades": "|".join(k for k, v in c.items() if v == "S") or None,
        "n_imagenes": len(a.get("mgaleriainmueble") or []),
        "descripcion": a.get("comment"),
        "portal": "metrocuadrado",
        "barrio_catalogo": (a.get("mbarrio") or "").strip() or None,
        "tipo_anunciante": a.get("OwnerType"),
        "antiguedad_texto": c.get("tiempoConstruido"),
        "ubicacion_origen": origen,
    }
    for k in NUMERICOS:
        try:
            fila[k] = float(fila[k]) if fila[k] not in (None, "", "NA") else None
        except (TypeError, ValueError):
            fila[k] = None
    return fila


def conservar(previo: pd.DataFrame, hoy_: pd.DataFrame) -> pd.DataFrame:
    """La ubicación propia de los avisos de hoy que ya la tenían (el portal dejó de darla el 28-nov): vale más que la
    'cercana'. La usa consolidar antes de guardar; los dos con el id en el índice. El nombre de quien publica, que
    también dejó de dar, no se recupera: era la persona de contacto de la inmobiliaria."""
    h = hoy_.copy()
    p = previo.reindex(h.index)
    if "ubicacion_origen" not in h:
        h["ubicacion_origen"] = None
    origen = previo["ubicacion_origen"] if "ubicacion_origen" in previo else pd.Series("aviso", index=previo.index)
    buena = p["latitud"].notna() & origen.reindex(h.index).fillna("aviso").eq("aviso") & h["ubicacion_origen"].ne("aviso")
    h.loc[buena, ["latitud", "longitud"]] = p.loc[buena, ["latitud", "longitud"]].to_numpy()
    h.loc[buena, "ubicacion_origen"] = "aviso"
    return h


def recuperar(crudo: Path, subir: bool = False) -> None:
    """Una vez (16-dic): devuelve al estado las ubicaciones que se borraron desde el 28-nov, con el último crudo que las
    traía (el del 26-nov, que R2 borra a los 30 días)."""
    from src.almacen import COMPRESION
    from src.consolidar import rutas
    r = rutas(RAIZ)
    estado = pd.read_parquet(r.avisos)
    viejo = pd.read_parquet(crudo).drop_duplicates("id_inmueble")
    viejo.index = viejo["id_inmueble"].astype(str)
    e = estado.set_index(estado["id_inmueble"].astype(str))
    antes = e["latitud"].notna().sum()
    if "ubicacion_origen" not in e:
        e["ubicacion_origen"] = np.where(e["latitud"].notna(), "aviso", None)
    e = conservar(viejo, e).reset_index(drop=True)
    print(f"Con ubicación: {antes:,} → {e['latitud'].notna().sum():,} (de {len(e):,})")
    guardar_parquet(e, r.avisos, compression=COMPRESION)
    if subir:
        from src import almacen
        almacen.subir_archivo(r.avisos, f"{r.r2}/avisos.parquet")


class Barrido:
    """Camina por precio las unidades de un grupo (ver el docstring del módulo). Guarda avances cada
    GUARDAR_CADA páginas y, si se relanza el mismo día, retoma donde iba (sirve en local; en el CI cada
    job arranca limpio)."""

    GUARDAR_CADA = 50

    def __init__(self, nombre: str, pausa: float = 1.0):
        self.pausa = pausa
        self.s = requests.Session()
        self.avisos: dict[str, dict] = {}                      # id → fila ya aplanada
        self.paginas: list[dict] = []
        self.sin_resolver: list[str] = []
        self.hechos: dict[str, tuple[int, float | None, list[str]]] = {}
        self.ids: set[str] = set()                             # lo de la unidad en curso
        self.n_paginas = self.errores = 0
        self.avance = carpetas(RAIZ)[0] / f"{nombre}_{hoy()}.avance.json"
        if self.avance.exists():                                         # retomar
            av = json.loads(self.avance.read_text())
            self.avisos = av["avisos"]                                    # sin_resolver se rehace al recorrer
            self.paginas = [g for g in av["paginas"] if g["total"] is not None]   # las fallidas se reintentan
            self.hechos = {g["ruta"]: (g["total"], g["piso"], g["ids"]) for g in self.paginas}
            print(f"↩️  Retomando: {len(self.hechos)} páginas y {len(self.avisos):,} avisos ya leídos", flush=True)
        self.t0 = time.time()

    def guardar_avance(self) -> None:
        self.avance.parent.mkdir(parents=True, exist_ok=True)
        self.avance.write_text(json.dumps({"avisos": self.avisos, "paginas": self.paginas}, ensure_ascii=False))

    def leer(self, r: str) -> tuple[int | None, float | None]:
        """(total del filtro, precio más bajo de la página en millones; None si vino vacía).
        Total None: la página falló. Una página sin avisos vale 0 aunque declare otro total (el servidor
        relajó el filtro)."""
        if r not in self.hechos:
            try:
                total, res = pedir(self.s, r)
            except Exception as e:  # noqa: BLE001  una página caída no frena el barrido
                self.paginas.append({"ruta": r, "total": None, "piso": None, "ids": [], "error": str(e)[:120]})
                self.n_paginas += 1
                self.errores += 1
                return None, None
            finally:
                time.sleep(self.pausa)
            ids = []
            for a in res:
                ids.append(str(a.get("midinmueble")))
                self.avisos.setdefault(ids[-1], aplanar(a))
            precios = [float(a["mvalorventa"]) / 1e6 for a in res if float(a.get("mvalorventa") or 0) > 0]
            pagina = {"ruta": r, "total": total if res else 0, "piso": min(precios) if precios else None, "ids": ids}
            self.paginas.append(pagina)
            self.hechos[r] = (pagina["total"], pagina["piso"], ids)
            if len(self.paginas) % self.GUARDAR_CADA == 0:
                self.guardar_avance()
                print(f"   {len(self.paginas):,} páginas · {len(self.avisos):,} avisos · "
                      f"{(time.time() - self.t0) / 60:.0f} min", flush=True)
        total, piso, ids = self.hechos[r]
        self.ids.update(ids)
        self.n_paginas += 1
        return total, piso

    def caminar(self, tipo: str, zona: str, filtros: tuple[str, ...], techo: int, hasta: int = 0) -> None:
        """Todos los avisos de la unidad con precio en (hasta, techo] millones."""
        while techo > hasta:
            r = ruta(tipo, zona, *filtros, f"{techo}-millones")
            total, piso = self.leer(r)
            if total is None:                          # falló: lo que queda bajo este techo no se leyó
                self.sin_resolver.append(r)
                return
            if total <= POR_PAGINA or piso is None or piso <= hasta:
                return
            siguiente = math.ceil(piso)
            if siguiente >= techo:                     # más de 50 en (techo-1, techo]: partir el escalón
                self.partir(tipo, zona, filtros, techo)
                siguiente = techo - 1
            techo = siguiente

    def partir(self, tipo: str, zona: str, filtros: tuple[str, ...], techo: int) -> None:
        """Parte un escalón de empate por el primer filtro de EMPATES que la unidad aún no use."""
        empates = EMPATES if tipo in VIVIENDA else EMPATES_OTROS
        libres = [(p, v) for p, v in empates if not any(re.fullmatch(p.replace("{}", r"\d+"), f) for f in filtros)]
        if not libres:
            self.sin_resolver.append(ruta(tipo, zona, *filtros, f"{techo}-millones"))
            return
        patron, valores = libres[0]
        for v in valores:
            self.caminar(tipo, zona, (*filtros, patron.format(v)), techo, techo - 1)

    def unidad(self, tipo: str, zona: str, filtros: tuple[str, ...] = ()) -> dict:
        """Recorre una unidad entera: su primera página (trae también los avisos sin precio) y la caminata."""
        self.ids, self.n_paginas, self.errores, antes = set(), 0, 0, len(self.sin_resolver)
        r = ruta(tipo, zona, *filtros)
        total, _ = self.leer(r)
        if total is None or total > POR_PAGINA:
            self.caminar(tipo, zona, filtros, TECHO)
        return {"unidad": r, "declarado": total or 0, "unicos": len(self.ids), "paginas": self.n_paginas,
                "errores": self.errores, "sin_resolver": len(self.sin_resolver) - antes}


# ── 1. Plan ──────────────────────────────────────────────────────────────────
MINUTOS_PLAN = 50                    # el job del plan tiene 60


ZONAS_DIARIAS = ["dep-cauca"]        # Valle del Cauca y Cauca (Cali, Jamundí y Yumbo): lo que usa el producto


def repartir(unidades: pd.DataFrame, grupos: int) -> list[int]:
    """Cada unidad al grupo con menos carga (reparto voraz), de la más grande a la más chica. Devuelve la carga."""
    unidades.sort_values("declarado", ascending=False, inplace=True)
    unidades.reset_index(drop=True, inplace=True)
    carga, asignado = [0] * grupos, []
    for n in unidades["declarado"]:
        g = carga.index(min(carga))
        asignado.append(g)
        carga[g] += n
    unidades["grupo"] = asignado
    return carga


def plan(grupos: int, pausa: float = 1.0, zonas: list[str] | None = None) -> pd.DataFrame:
    """Totales por tipo y departamento (y por habitaciones en los grandes) → unidades repartidas en
    `grupos` de carga parecida. La carga es el total declarado: las páginas le son proporcionales. Con `zonas`, solo
    esas (p. ej. dep-cauca): sin las consultas del total del país, que pasa a ser la suma de sus unidades."""
    global ESPERA_MAX
    ESPERA_MAX = min(ESPERA_MAX, 120)          # el portal puede pedir 15 min: mejor el último plan bueno
    s = requests.Session()
    fin = time.monotonic() + MINUTOS_PLAN * 60

    def total(r: str) -> int:
        if time.monotonic() > fin:
            raise Limitado(f"el plan pasó de {MINUTOS_PLAN} min (el job tiene 45)")
        n, res = pedir(s, r)
        time.sleep(pausa)
        return n if res else 0                     # sin avisos: el servidor relajó el filtro

    nacional, filas = {}, []
    deps = [d for d in DEPARTAMENTOS if not zonas or f"dep-{d}" in zonas]
    for tipo in TIPOS:
        if not zonas:
            nacional[tipo] = total(ruta(tipo))
        for d in deps:
            zona = f"dep-{d}"
            n = total(ruta(tipo, zona))
            if n > GRANDE and tipo in VIVIENDA:
                filas += [{"tipo": tipo, "zona": zona, "filtro": f"{h}-habitaciones",
                           "declarado": total(ruta(tipo, zona, f"{h}-habitaciones"))} for h in HABITACIONES]
            elif n:
                filas.append({"tipo": tipo, "zona": zona, "filtro": "", "declarado": n})
        suma = sum(f["declarado"] for f in filas if f["tipo"] == tipo)
        nacional.setdefault(tipo, suma)
        print(f"{tipo}: {nacional[tipo]:,} {'en las zonas' if zonas else 'en el país'} · {suma:,} en las unidades",
              flush=True)
    unidades = pd.DataFrame(filas)
    unidades = unidades[unidades["declarado"] > 0].copy()
    carga = repartir(unidades, grupos)
    trabajo = carpetas(RAIZ)[0]
    trabajo.mkdir(parents=True, exist_ok=True)
    unidades.to_csv(trabajo / "plan.csv", index=False)
    (trabajo / "nacional.json").write_text(json.dumps(
        {"total_nacional": sum(nacional.values()), "por_tipo": nacional, "fecha": hoy(), "zonas": zonas or None}))
    print(f"Plan: {len(unidades)} unidades en {grupos} grupos · avisos por grupo: {carga}")
    return unidades


# El último plan que salió bien, en R2: si el de hoy no se puede hacer (429, 27-nov), se barre con ese. Solo sirve para
# repartir las unidades entre los grupos y medir la cobertura, y de un día a otro casi no cambia.
PLAN_R2 = {"plan.csv": f"raw/{RAIZ}_http/plan_ultimo.csv", "nacional.json": f"raw/{RAIZ}_http/plan_ultimo_nacional.json"}


def guardar_plan() -> None:
    from src import almacen
    trabajo = carpetas(RAIZ)[0]
    for archivo, clave in PLAN_R2.items():
        almacen.subir_archivo(trabajo / archivo, clave)


def edad_plan_anterior() -> int | None:
    """Días que tiene el último plan bueno de R2, o None si no hay."""
    from src import almacen
    from datetime import date
    s3, bucket = almacen._cliente()
    try:
        d = json.loads(s3.get_object(Bucket=bucket, Key=PLAN_R2["nacional.json"])["Body"].read())
    except s3.exceptions.NoSuchKey:
        return None
    return (date.fromisoformat(hoy()) - date.fromisoformat(d["fecha"])).days


def plan_anterior(zonas: list[str] | None = None, grupos: int = 4) -> None:
    """El último plan bueno de R2; con `zonas`, solo sus unidades, repartidas otra vez entre los grupos (y el total,
    la suma de esas unidades)."""
    from src import almacen
    s3, bucket = almacen._cliente()
    trabajo = carpetas(RAIZ)[0]
    trabajo.mkdir(parents=True, exist_ok=True)
    for archivo, clave in PLAN_R2.items():
        s3.download_file(bucket, clave, str(trabajo / archivo))
    unidades = pd.read_csv(trabajo / "plan.csv", keep_default_na=False)
    nac = json.loads((trabajo / "nacional.json").read_text())
    if zonas:
        unidades = unidades[unidades["zona"].isin(zonas)].copy()
        repartir(unidades, grupos)
        unidades.to_csv(trabajo / "plan.csv", index=False)
        por_tipo = unidades.groupby("tipo")["declarado"].sum().astype(int).to_dict()
        nac = {**nac, "total_nacional": int(sum(por_tipo.values())), "por_tipo": por_tipo, "zonas": zonas}
        (trabajo / "nacional.json").write_text(json.dumps(nac))
    print(f"⚠️  Con el último plan que salió bien ({nac.get('fecha')}): {len(unidades)} unidades"
          + (f" de {', '.join(zonas)}" if zonas else ""))


# ── 2. Barrer ────────────────────────────────────────────────────────────────
def barrer(grupo: int, pausa: float = 1.0, solo: int | None = None) -> pd.DataFrame:
    trabajo, _ = carpetas(RAIZ)
    unidades = pd.read_csv(trabajo / "plan.csv", keep_default_na=False)
    unidades = unidades[unidades["grupo"] == grupo]
    if solo:
        unidades = unidades.tail(solo)                 # para pruebas: las unidades más chicas
    b = Barrido(f"grupo{grupo}", pausa)
    informe = []
    for i, u in enumerate(unidades.itertuples(), 1):
        inf = b.unidad(u.tipo, u.zona, (u.filtro,) if u.filtro else ())
        informe.append(inf)
        print(f"[{i}/{len(unidades)}] {inf['unidad']:50} {inf['unicos']:>6}/{inf['declarado']:<6} "
              f"({inf['unicos'] / max(inf['declarado'], 1):.0%}) · {inf['paginas']} págs · {inf['errores']} errores · "
              f"{inf['sin_resolver']} sin resolver · {(time.time() - b.t0) / 60:.0f} min", flush=True)
    b.guardar_avance()
    df = pd.DataFrame(list(b.avisos.values()))
    guardar_parquet(df, trabajo / f"barrido_{grupo}.parquet")
    pd.DataFrame(informe).to_csv(trabajo / f"informe_{grupo}.csv", index=False)
    print(f"Grupo {grupo}: {len(df):,} avisos únicos · {sum(x['paginas'] for x in informe):,} páginas · "
          f"{(time.time() - b.t0) / 60:.1f} min")
    return df


# ── 3. Juntar ────────────────────────────────────────────────────────────────
def juntar(subir: bool) -> dict:
    trabajo, salida = carpetas(RAIZ)
    df = pd.concat([pd.read_parquet(p) for p in sorted(trabajo.glob("barrido_*.parquet"))], ignore_index=True)
    informe = pd.concat([pd.read_csv(p) for p in sorted(trabajo.glob("informe_*.csv"))], ignore_index=True)
    filas = len(df)
    df = df.drop_duplicates("id_inmueble", keep="first").reset_index(drop=True)
    fecha = hoy()
    plan = json.loads((trabajo / "nacional.json").read_text())
    nacional = plan["total_nacional"]
    reporte = {
        "fecha": fecha,
        "raiz": RAIZ,
        "segmentos": int(len(informe)),
        "paginas": int(informe["paginas"].sum()),
        "errores_pagina": int(informe["errores"].sum()),
        "filas_leidas": int(filas),
        "avisos_unicos": int(len(df)),
        "total_nacional_declarado": int(nacional),
        "cobertura": round(len(df) / nacional, 4),
        "segmentos_bajo_90pct": informe.loc[informe["unicos"] < 0.9 * informe["declarado"], "unidad"].tolist(),
        "escalones_sin_resolver": int(informe["sin_resolver"].sum()),
        # Solo unas zonas (desde el 27-nov, dep-cauca): consolidar cuenta las ausencias solo en sus ciudades
        **({"zonas": plan["zonas"]} if plan.get("zonas") else {}),
    }
    destino = salida / fecha / f"{RAIZ}.parquet"
    destino.parent.mkdir(parents=True, exist_ok=True)
    from src.almacen import COMPRESION
    guardar_parquet(df, destino, compression=COMPRESION)
    (destino.parent / "reporte.json").write_text(json.dumps(reporte, ensure_ascii=False, indent=2))
    print(json.dumps(reporte, ensure_ascii=False, indent=2))
    print(f"💾 {destino} ({destino.stat().st_size / 1e6:.1f} MB)")
    if subir:
        from src import almacen
        almacen.subir_archivo(destino, f"raw/{RAIZ}_http/fecha={fecha}/scrape.parquet")
        almacen.subir_archivo(destino.parent / "reporte.json", f"raw/{RAIZ}_http/fecha={fecha}/reporte.json")
    return reporte


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Barrido diario de Metrocuadrado (vivienda en venta, todo el país)")
    p.add_argument("--pausa", type=float, default=1.0, help="segundos entre páginas (cortesía)")
    sub = p.add_subparsers(dest="accion", required=True)
    a = sub.add_parser("plan")
    a.add_argument("--grupos", type=int, default=4)
    a.add_argument("--respaldo", action="store_true",
                   help="guardar en R2 el plan si sale bien y, si no, usar el último que salió bien (el CI)")
    a.add_argument("--cada", type=int, help="con --respaldo: rehacerlo solo si el último bueno tiene N días o más")
    a.add_argument("--zonas", nargs="+", help="solo estas zonas (p. ej. dep-cauca: Valle del Cauca y Cauca)")
    b = sub.add_parser("barrer")
    b.add_argument("--grupo", type=int, required=True)
    b.add_argument("--solo", type=int, help="solo las N unidades más chicas del grupo (pruebas)")
    j = sub.add_parser("juntar")
    j.add_argument("--subir", action="store_true")
    u = sub.add_parser("recuperar", help="una vez: las ubicaciones perdidas desde el 28-nov")
    u.add_argument("--crudo", type=Path, required=True)
    u.add_argument("--subir", action="store_true")
    args = p.parse_args(argv)
    if args.accion == "recuperar":
        return recuperar(args.crudo, args.subir)

    edad = edad_plan_anterior() if args.accion == "plan" and args.respaldo and args.cada else None
    if edad is not None and edad < args.cada:
        plan_anterior(args.zonas, args.grupos)
        print(f"   (tiene {edad} días: se rehace cada {args.cada}; así se ahorran ~280 consultas al portal)")
    elif args.accion == "plan":
        try:
            plan(args.grupos, args.pausa, args.zonas)
            if args.respaldo:
                guardar_plan()
        except (Limitado, requests.RequestException, ValueError) as e:
            if not args.respaldo:
                raise
            print(f"⚠️  El plan de hoy no se pudo hacer ({type(e).__name__}: {e})")
            plan_anterior(args.zonas, args.grupos)
    elif args.accion == "barrer":
        barrer(args.grupo, args.pausa, args.solo)
    else:
        juntar(args.subir)


if __name__ == "__main__":
    main()
