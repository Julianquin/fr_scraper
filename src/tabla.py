"""
La tabla de oportunidades: TODAS las viviendas en venta, puntuadas, no solo las nuevas de la semana.

La alerta y el canal solo miran lo que se publicó o bajó de precio en los últimos días. Aquí pasan por el mismo filtro
todas las activas de Cali, Jamundí y Yumbo, una fila por inmueble (registro único: sin repetidos entre avisos ni entre
portales), con cuatro vistas:

  - Oportunidades: los criterios del canal (canal.CRITERIOS: ≥20 % bajo sus similares, ≥10 % bajo el modelo, confianza
    alta), sea cual sea su antigüedad. Con una diferencia: las que piden entre un 35 y un 45 % menos (op.DESC_VERIFICAR),
    que el canal aparta para no publicar un error, aquí salen marcadas con «Revisar»: son para mirarlas, y quitarlas
    escondía las más llamativas (5 de las 14 publicadas por el canal del 1 al 14-dic ya pasaban del 35 %);
  - Bajaron de precio: en los últimos DIAS_BAJADA días;
  - Para captar: llevan de 4 a 12 meses y piden de más (los criterios del informe semanal);
  - Todas: el mercado entero, con sus filtros.

La antigüedad va siempre a la vista: una vivienda que lleva un año pidiendo poco suele estar vendida, desactualizada o
tener algún problema (medido el 14-nov, src/canal.py). Las republicadas cuentan desde su primer aviso. Uno de los
portales no dice cuándo se publicó: ahí va desde cuándo la vemos, como mínimo («más de 48 días»).

Es privada, como los mapas: escribe en docs/mapa/ (no se versiona), mapa.yml la sube a R2 (mapas/) y el Worker
cloudflare/mapas/ la sirve solo con clave. Sin datos de anunciantes y sin nombrar los portales (un solo mercado).

  docs/mapa/oportunidades.html         la página (tabla, filtros, ficha y Excel de lo filtrado)
  docs/mapa/datos/oportunidades.json   los datos, por columnas

Uso:
    python -m src.tabla                    # Cali, con Jamundí y Yumbo
"""
from __future__ import annotations
import argparse
import json

import numpy as np
import pandas as pd

from src import canal, credito, informe_semanal, rentabilidad, unificar, viz_map, zonas
from src import oportunidades as op
from src.mapa_ciudad import DOMINIOS, SALIDA, _ruta, ultimo_barrido

DIAS_BAJADA = 30
MAX_EXCEL = 1500            # filas por descarga: caben todas las oportunidades, no el mercado entero
MIN_VIVIENDAS = 5000        # con menos, algo falló al bajar los datos: mejor dejar la tabla de ayer
NIVELES = ["barrio", "1 km", "comuna"]
CONFIANZAS = ["Alta", "Media", "Baja"]


def _por_partes(candidatos: pd.DataFrame, pool: pd.DataFrame, calcular) -> pd.DataFrame:
    """`calcular(candidatos, pool)` por tipo y estrato. Los similares son siempre del mismo tipo y, si se conoce, del
    mismo estrato (op._comparables): el resultado es el mismo y buscar en 17.000 avisos es mucho más rápido."""
    partes = []
    for (tipo, estrato), c in candidatos.groupby(["Tipo_propiedad", "Estrato"], dropna=False):
        p = pool[pool["Tipo_propiedad"] == tipo]
        partes.append(calcular(c, p[p["Estrato"] == estrato] if pd.notna(estrato) else p))
    return pd.concat(partes, ignore_index=True)


def vistas_desde(raiz: str = "m2_venta") -> pd.Series:
    """Por aviso, el primer día que lo vio el barrido (para los que no traen fecha de publicación: «al menos»)."""
    from src.consolidar import rutas
    partes = [pd.read_parquet(p, columns=["fecha", "id_inmueble", "evento"])
              for p in sorted(rutas(raiz).historial.glob("fecha=*.parquet"))]
    if not partes:
        return pd.Series(dtype="datetime64[ns]")
    h = pd.concat(partes, ignore_index=True)
    h = h[h["evento"].isin(["alta", "descubierto"])]
    return pd.to_datetime(h.groupby(h["id_inmueble"].astype(str))["fecha"].min())


def datos(ciudad: str, hasta: pd.Timestamp) -> pd.DataFrame:
    """Una fila por inmueble activo, con todo lo que muestra la tabla."""
    op.FUENTE = viz_map.FUENTE = "http"
    op.INICIO_DATOS = pd.Timestamp("1900-01-01")           # con el barrido, first_seen es la publicación real
    avisos = unificar.unificar(ciudad)[0]
    pool, _, _ = op.mercado(ciudad, op.cargar(ciudad), avisos)

    # Un inmueble, una fila: su aviso más barato (y, a igual precio, el que trae fecha de publicación)
    n_avisos = pool.groupby("_grupo").size()
    v = (pool.assign(_sin=pool["first_seen"].isna()).sort_values(["Precio", "_sin"])
         .drop_duplicates("_grupo").drop(columns="_sin").reset_index(drop=True))
    v["n_avisos"] = v["_grupo"].map(n_avisos)

    hist = op.historial(hasta)
    v = _por_partes(v, pool, lambda c, p: op.calificar(p, c, hist))
    v = _por_partes(v, rentabilidad.arriendos(ciudad), rentabilidad.estimar)
    v = op.con_modelo(v)
    v = rentabilidad.con_tipicas(v)         # y lo que rinde su zona: casi todas con rentabilidad, y con menos error

    # El mismo inmueble en el otro portal (también los de Jamundí y Yumbo, cada uno con su registro)
    v["m2_precio"], v["m2_url"] = np.nan, None
    for a in [avisos] + [unificar.unificar(m)[0] for m in zonas.EXTENSION.get(ciudad, [])]:
        otro = op.en_metrocuadrado(v, a)
        falta = (v["portal"] == "FincaRaíz") & v["m2_url"].isna()
        v["m2_precio"] = v["m2_precio"].where(~falta, pd.to_numeric(otro["m2_precio"], errors="coerce"))
        v["m2_url"] = v["m2_url"].where(~falta, otro["m2_url"])

    # Antigüedad: desde el primer aviso si se republicó; sin fecha de publicación, desde que la vemos (al menos)
    v = v.join(op.republicados(hasta), on="id_inmueble")
    visto = v["id_inmueble"].astype(str).map(vistas_desde())
    desde = v["first_seen"].fillna(visto)
    v["al_menos"] = v["first_seen"].isna() & visto.notna()
    v["republicada"] = v["rep_desde"].notna() & (v["rep_desde"] < desde)
    v["dias"] = (hasta - desde.where(~v["republicada"], v["rep_desde"])).dt.days.clip(lower=0)

    b = op.ultimas_bajadas(hasta - pd.Timedelta(days=DIAS_BAJADA - 1), hasta).set_index("id_inmueble")
    v["baja"] = v["id_inmueble"].map(b["baja"])
    v["baja_dias"] = (hasta - pd.to_datetime(v["id_inmueble"].map(b["fecha_baja"]))).dt.days
    v["baja_antes"] = v["id_inmueble"].map(b["precio_antes"])

    c = canal.CRITERIOS
    v["es_oportunidad"] = (v["motivo_descarte"].isna() & (v["descuento"] >= c["bajo_similares"]) & (v["bajo_modelo"] >= c["bajo_modelo"])
                           & (v["confianza"] == c["confianza"]))
    v["es_bajada"] = v["baja"].notna() & v["motivo_descarte"].isna()
    lo, hi = informe_semanal.CAPTAR_SOBRE
    v["es_captar"] = (v["dias"].between(*informe_semanal.CAPTAR_DIAS) & v["descuento"].between(-hi, -lo)
                      & v["motivo_descarte"].isna() & (v["confianza"] != "Baja"))

    # Tres de sus similares, solo donde se van a mirar (oportunidades y bajadas)
    v["similares"] = None
    for i, r in v[v["es_oportunidad"] | v["es_bajada"]].iterrows():
        if pd.notna(r["nivel_comps"]):
            v.at[i, "similares"] = [[round(x["Precio"] / 1e6, 3), round(x["Area_m2"]), *_enlace(x["URL detalle"])]
                                    for _, x in op.tres_comparables(r, pool).iterrows()]
    return v


def _enlace(url) -> list:
    """[dominio (0 o 1), ruta] de un aviso; [None, None] si no es de los portales conocidos."""
    for i, d in enumerate(DOMINIOS.values()):
        if isinstance(url, str) and url.startswith(d + "/"):
            return [i, _ruta(url, d)]
    return [None, None]


def _num(s: pd.Series, dec: int = 0, por: float = 1) -> list:
    """Números para el JSON: redondeados, enteros si no llevan decimales y None donde no hay dato."""
    x = pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan) * por
    return [None if pd.isna(y) else (round(float(y), dec) if dec else int(round(float(y)))) for y in x]


def _indice(s: pd.Series, valores: list) -> list:
    pos = {x: i for i, x in enumerate(valores)}
    return [pos.get(x) if pd.notna(x) else None for x in s]


def a_json(v: pd.DataFrame, ciudad: str, fecha: str) -> dict:
    tipos = [t for t in op.TIPOS if (v["Tipo_propiedad"] == t).any()]
    municipios = zonas.EXTENSION.get(ciudad, [])
    nombres = [z for z in v["zona_nombre"].dropna().unique() if z not in municipios]
    numero = lambda z: (0, int(z.split()[-1])) if z.split()[-1].isdigit() else (1, z)
    lugares = sorted(nombres, key=numero) + [m for m in municipios if (v["zona_nombre"] == m).any()]
    barrios = sorted(v["barrio_oficial"].dropna().unique())
    edades = sorted(v["Antiguedad"].dropna().unique())
    enlaces = [_enlace(u) for u in v["URL detalle"]]
    otros = [_enlace(u) for u in v["m2_url"]]
    f = credito.para_ficha(100e6, ciudad)                   # la cuota es proporcional al precio: basta la de 100 M
    return {
        "ciudad": ciudad, "fecha": fecha, "dominios": list(DOMINIOS.values()), "max_excel": MAX_EXCEL,
        "dias_bajada": DIAS_BAJADA, "tipos": tipos, "zonas": lugares, "barrios": barrios, "edades": edades,
        "municipios": municipios,
        "criterios": {"similares": round(canal.CRITERIOS["bajo_similares"] * 100),
                      "modelo": round(canal.CRITERIOS["bajo_modelo"] * 100)},
        "credito": {"cuota": f["cuota"] / 100e6, "cuota_uvr": f["cuota_uvr"] / 100e6 if f["cuota_uvr"] else None,
                    "tasa": f["tasa"], "tasa_uvr": f["tasa_uvr"], "financiado": f["financiado"],
                    "años": f["años"]} if f else None,
        "col": {
            "tipo": _indice(v["Tipo_propiedad"], tipos), "zona": _indice(v["zona_nombre"], lugares),
            "barrio": _indice(v["barrio_oficial"], barrios), "m2": _num(v["Area_m2"]),
            "hab": _num(v["Habitaciones"]), "banos": _num(v["Baños"]), "parq": _num(v["Parqueaderos"]),
            "piso": _num(v["Piso"]), "estrato": _num(v["Estrato"]), "edad": _indice(v["Antiguedad"], edades),
            "admin": _num(v["Administracion"], 3, 1e-6),
            "precio": _num(v["Precio"], 3, 1e-6), "sim": _num(v["descuento"], 1, 100),
            "sim_n": _num(v["n_comps"]), "sim_m2": _num(v["med_comps"], 2, 1e-6),
            "sim_donde": _indice(v["nivel_comps"], NIVELES), "conf": _indice(v["confianza"], CONFIANZAS),
            "mod": _num(v["bajo_modelo"], 1, 100), "mod_precio": _num(v["modelo_precio"], 0, 1e-6),
            "mod_p10": _num(v["modelo_p10"], 0, 1e-6), "mod_p90": _num(v["modelo_p90"], 0, 1e-6),
            "dias": _num(v["dias"]), "al_menos": v["al_menos"].astype(int).tolist(),
            "republicada": v["republicada"].astype(int).tolist(),
            "baja": _num(v["baja"], 1, 100), "baja_dias": _num(v["baja_dias"]),
            "baja_antes": _num(v["baja_antes"], 3, 1e-6), "n_bajadas": _num(v["n_bajadas"]),
            "rentab": _num(v["rentab_bruta"], 1, 100), "canon": _num(v["canon_est"], 2, 1e-6),
            "canon_zona": (v["metodo_arr"] == "tipica").astype(int).tolist(), "arr_n": _num(v["n_arr"]),
            "avisos": _num(v["n_avisos"]), "dom": [e[0] for e in enlaces], "ruta": [e[1] for e in enlaces],
            "otro_dom": [e[0] for e in otros], "otro_ruta": [e[1] for e in otros],
            "otro_precio": _num(v["m2_precio"], 3, 1e-6),
            "ojo": [m if pd.notna(m) else ("pide muy por debajo, puede ser un error" if r else None)
                    for m, r in zip(v["motivo_descarte"], v["verificar"])],
            "vista": [int(a) + 2 * int(b) + 4 * int(c) for a, b, c in
                      zip(v["es_oportunidad"], v["es_bajada"], v["es_captar"])],
            "similares": v["similares"].tolist(),
        },
    }


def generar(ciudad: str = "Cali") -> dict:
    fecha = ultimo_barrido()
    v = datos(ciudad, pd.Timestamp(fecha))
    if len(v) < MIN_VIVIENDAS:
        raise SystemExit(f"Solo {len(v)} viviendas (se esperan más de {MIN_VIVIENDAS}): no se escribe la tabla")
    d = a_json(v, ciudad, fecha)
    (SALIDA / "datos").mkdir(parents=True, exist_ok=True)
    ruta = SALIDA / "datos" / "oportunidades.json"
    ruta.write_text(json.dumps(d, separators=(",", ":"), ensure_ascii=False, allow_nan=False), encoding="utf-8")
    (SALIDA / "oportunidades.html").write_text(PAGINA, encoding="utf-8")
    print(f"✅ {len(v):,} viviendas · {v['es_oportunidad'].sum()} oportunidades ({(v['es_oportunidad'] & (v['dias'] < 7) & ~v['al_menos']).sum()} "
          f"de la última semana) · {v['es_bajada'].sum()} bajaron en {DIAS_BAJADA} días · {v['es_captar'].sum()} para captar "
          f"· {ruta.stat().st_size / 1e6:.1f} MB")
    return d


PAGINA = r"""<!doctype html>
<html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Oportunidades de vivienda</title>
<style>
  :root { --ink:#0b0b0b; --ink-2:#52514e; --line:#e1e0d9; --plane:#f6f6f3; --surface:#ffffff; --blue:#1c5cab;
          --blue-bg:#e3eefb; --orange:#a8410f; --orange-bg:#fdeadf; --on:#ffffff; }
  @media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {
          --ink:#f0efec; --ink-2:#c3c2b7; --line:#2c2c2a; --plane:#1a1a19; --surface:#0d0d0d; --blue:#86b6ef;
          --blue-bg:#14283f; --orange:#f3a37c; --orange-bg:#3a1d10; --on:#0b0b0b; } }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--surface); color: var(--ink); font: 15px/1.45 Inter, system-ui, -apple-system, "Segoe UI", sans-serif; }
  main { max-width: 1240px; margin: 0 auto; padding: 22px 16px 60px; }
  h1 { font-size: 24px; line-height: 1.2; margin: 0 0 4px; }
  a { color: var(--blue); font-weight: 600; text-decoration: none; } a:hover { text-decoration: underline; }
  .sub, .nota { color: var(--ink-2); margin: 0; font-size: 14px; }
  button, select, input { font: inherit; color: inherit; background: var(--surface); border: 1px solid var(--line);
                          border-radius: 8px; padding: 8px 10px; min-height: 40px; }
  button { cursor: pointer; } :focus-visible { outline: 2px solid var(--blue); outline-offset: 2px; }
  .vistas { display: flex; flex-wrap: wrap; gap: 8px; margin: 18px 0 8px; }
  .vistas button { font-weight: 600; } .vistas small { font-weight: 400; margin-left: 6px; font-variant-numeric: tabular-nums; }
  .vistas button[aria-pressed="true"] { background: var(--blue); border-color: var(--blue); color: var(--on); }
  .filtros { display: grid; grid-template-columns: repeat(auto-fill, minmax(150px, 1fr)); gap: 10px; margin: 14px 0; }
  .filtros label { display: block; min-width: 0; font-size: 13px; color: var(--ink-2); }
  .filtros select, .filtros input { display: block; width: 100%; margin-top: 3px; color: var(--ink); font-size: 16px; }
  .barra { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; margin: 4px 0 10px; }
  .barra b { margin-right: auto; font-variant-numeric: tabular-nums; }
  table { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }
  th { text-align: right; font-size: 13px; color: var(--ink-2); font-weight: 600; padding: 8px 10px; border-bottom: 1px solid var(--line);
       position: sticky; top: 0; background: var(--surface); z-index: 1; white-space: nowrap; }
  th:first-child, td:first-child { text-align: left; }
  td { text-align: right; padding: 11px 10px; border-bottom: 1px solid var(--line); vertical-align: top; }
  td span { display: block; color: var(--ink-2); font-size: 13px; }
  tr.fila td:not(:first-child) { white-space: nowrap; }
  summary { display: none; font-weight: 600; cursor: pointer; padding: 10px 0; }
  tr.fila { cursor: pointer; } tr.fila:hover td { background: var(--plane); }
  .abrir { all: unset; cursor: pointer; font-weight: 600; } .abrir:focus-visible { outline: 2px solid var(--blue); outline-offset: 2px; }
  .menos { color: var(--blue); font-weight: 700; } .mas { color: var(--orange); font-weight: 700; }
  .ojo { color: var(--orange); }
  .ficha td { text-align: left; background: var(--plane); padding: 16px; }
  .ficha dl { display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 14px 22px; margin: 0; }
  .ficha dt { font-size: 13px; color: var(--ink-2); } .ficha dd { margin: 2px 0 0; }
  .ficha .avisos { margin: 14px 0 0; display: flex; flex-wrap: wrap; gap: 6px 18px; }
  .pie { margin-top: 22px; display: grid; gap: 8px; max-width: 75ch; }
  #mas { display: block; margin: 18px auto 0; min-width: 200px; } [hidden] { display: none !important; }
  @media (max-width: 760px) {
    thead { display: none; } table, tbody { display: block; }
    tr.fila { display: grid; grid-template-columns: 1fr 1fr; gap: 8px 14px; padding: 14px 0; border-bottom: 1px solid var(--line); }
    tr.fila td { display: block; text-align: left; padding: 0; border: 0; }
    tr.fila td:first-child, tr.fila td.ver { grid-column: 1 / -1; }
    tr.fila td[data-t]::before { content: attr(data-t); display: block; font-size: 12px; color: var(--ink-2); }
    tr.fila td.sin { display: none; }
    tr.ficha, .ficha td { display: block; } .filtros { grid-template-columns: 1fr 1fr; margin-top: 4px; } summary { display: list-item; }
  }
</style></head><body><main>
<h1>Oportunidades de vivienda</h1>
<p class="sub" id="sub">Cargando las viviendas…</p>
<div class="vistas" id="vistas" role="group" aria-label="Vistas"></div>
<p class="nota" id="explica"></p>
<details id="caja" open><summary>Filtros y orden</summary>
<div class="filtros" id="filtros">
  <label>Zona <select id="f-zona"><option value="">Todas</option></select></label>
  <label>Barrio <input id="f-barrio" type="search" placeholder="Ciudad Jardín" autocomplete="off"></label>
  <label>Tipo <select id="f-tipo"><option value="">Todos</option></select></label>
  <label>Precio desde (millones) <input id="f-pmin" type="number" min="0" inputmode="numeric"></label>
  <label>Precio hasta (millones) <input id="f-pmax" type="number" min="0" inputmode="numeric"></label>
  <label>Área mínima (m²) <input id="f-m2" type="number" min="0" inputmode="numeric"></label>
  <label>Habitaciones <select id="f-hab"><option value="">Cualquiera</option><option value="1">1 o más</option><option value="2">2 o más</option><option value="3">3 o más</option><option value="4">4 o más</option></select></label>
  <label>Publicada hace <select id="f-dias"><option value="">Cualquier tiempo</option><option value="0-7">7 días o menos</option><option value="0-30">30 días o menos</option><option value="0-120">4 meses o menos</option><option value="121-99999">Más de 4 meses</option></select></label>
  <label>Bajo sus similares <select id="f-sim"><option value="">Cualquiera</option><option value="10">10 % o más</option><option value="20">20 % o más</option><option value="30">30 % o más</option></select></label>
  <label>Bajo el modelo <select id="f-mod"><option value="">Cualquiera</option><option value="10">10 % o más</option><option value="20">20 % o más</option><option value="30">30 % o más</option></select></label>
  <label>Ordenar por <select id="f-orden"></select></label>
</div></details>
<div class="barra"><b id="cuenta" aria-live="polite"></b>
  <button id="limpiar" type="button">Quitar filtros</button><button id="excel" type="button">Descargar en Excel</button></div>
<p class="nota ojo" id="aviso" role="status" hidden></p>
<table><thead><tr><th>Vivienda</th><th>Precio pedido</th><th>Frente a similares</th><th>Frente al modelo</th><th>Publicada hace</th><th>Última bajada</th><th>Rentabilidad</th><th></th></tr></thead>
<tbody id="filas"></tbody></table>
<button id="mas" type="button" hidden>Ver más</button>
<div class="pie nota" id="pie"></div>
</main>
<script>
"use strict";
const $ = id => document.getElementById(id), PAGINA = 50;
if (matchMedia("(max-width: 760px)").matches) $("caja").open = false;      // en el celular, primero las viviendas
const esc = s => String(s).replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
const num = (x, d = 0) => x.toLocaleString("es-CO", {minimumFractionDigits: 0, maximumFractionDigits: d, useGrouping: "always"});
const mill = (x, d = 3) => `$${num(x, d)} M`;
const sinTildes = s => s.normalize("NFD").replace(/[̀-ͯ]/g, "").toLowerCase();
const VISTAS = [["Oportunidades", 1], ["Bajaron de precio", 2], ["Para captar", 4], ["Todas", 0]];
const ORDENES = {recientes: ["Más recientes", i => C.dias[i] ?? 1e6], similares: ["Más bajo sus similares", i => -(C.sim[i] ?? -1e6)],
  modelo: ["Más bajo el modelo", i => -(C.mod[i] ?? -1e6)], barata: ["Precio, de menor a mayor", i => C.precio[i]],
  cara: ["Precio, de mayor a menor", i => -C.precio[i]], baja: ["Mayor bajada", i => -(C.baja[i] ?? -1)],
  rentab: ["Mayor rentabilidad", i => -(C.rentab[i] ?? -1)], antiguas: ["Más tiempo publicadas", i => -(C.dias[i] ?? -1)],
  demas: ["Más sobre sus similares", i => C.sim[i] ?? 1e6]};
const PREDETERMINADO = {1: "recientes", 2: "baja", 4: "demas", 0: "recientes"};
let D, C, vista = 1, lista = [], visibles = PAGINA, barriosN;

const enlace = (dom, ruta) => dom === null || dom === undefined ? null : D.dominios[dom] + ruta;
const lugar = i => [C.barrio[i] === null ? null : D.barrios[C.barrio[i]], C.zona[i] === null ? null : D.zonas[C.zona[i]]].filter(Boolean).join(", ");
const titulo = i => D.tipos[C.tipo[i]] + ` · ${num(C.m2[i])} m²` + (C.hab[i] ? ` · ${C.hab[i]} hab` : "");
function tiempo(i) {
  const d = C.dias[i];
  if (d === null) return "Sin dato";
  const t = d < 1 ? "hoy" : d < 60 ? `${d} día${d === 1 ? "" : "s"}` : d < 730 ? `${Math.round(d / 30.4)} meses` : `${Math.floor(d / 365)} años`;
  return (C.al_menos[i] ? "más de " : "") + t;
}
// p > 0: pide menos que la referencia
const frente = p => p === null ? "Sin dato" : Math.round(p) === 0 ? "igual" :
  `<b class="${p > 0 ? "menos" : "mas"}">${num(Math.abs(Math.round(p)))} % ${p > 0 ? "menos" : "más"}</b>`;

function fila(i) {
  const u = enlace(C.dom[i], C.ruta[i]);
  return `<tr class="fila" data-i="${i}"><td><button class="abrir" type="button" aria-expanded="false">${esc(titulo(i))}</button>` +
    `<span>${esc(lugar(i))}${C.estrato[i] ? " · estrato " + C.estrato[i] : ""}</span>${C.ojo[i] ? `<span class="ojo">Revisar: ${esc(C.ojo[i])}</span>` : ""}</td>` +
    `<td data-t="Precio pedido"><b>${mill(C.precio[i])}</b><span>${num(C.precio[i] / C.m2[i], 1)} M/m²</span></td>` +
    `<td data-t="Frente a similares">${frente(C.sim[i])}<span>${C.sim[i] === null ? "pocos similares" : `${C.sim_n[i]} similares`}</span></td>` +
    `<td data-t="Frente al modelo">${frente(C.mod[i])}<span>${C.mod_precio[i] === null ? "" : "estima " + mill(C.mod_precio[i])}</span></td>` +
    `<td data-t="Publicada hace">${tiempo(i)}${C.republicada[i] ? "<span>republicada</span>" : ""}</td>` +
    `<td data-t="Última bajada"${C.baja[i] === null ? ' class="sin"' : ""}>${C.baja[i] === null ? "–" : `<b>${num(C.baja[i], 1)} %</b><span>hace ${C.baja_dias[i]} d</span>`}</td>` +
    `<td data-t="Rentabilidad"${C.rentab[i] === null ? ' class="sin"' : ""}>${C.rentab[i] === null ? "–" : num(C.rentab[i], 1) + " %" + (C.canon_zona[i] ? "<span>aproximada</span>" : "")}</td>` +
    `<td class="ver">${u ? `<a href="${esc(u)}" target="_blank" rel="noopener">Ver aviso ↗</a>` : ""}</td></tr>`;
}
function ficha(i) {
  const c = D.credito, p = [], dato = (t, x) => { if (x) p.push(`<div><dt>${t}</dt><dd>${x}</dd></div>`); };
  dato("La vivienda", [C.banos[i] && `${C.banos[i]} baño${C.banos[i] === 1 ? "" : "s"}`, C.parq[i] && `${C.parq[i]} parqueadero${C.parq[i] === 1 ? "" : "s"}`,
    C.piso[i] && `piso ${C.piso[i]}`, C.edad[i] !== null && esc(D.edades[C.edad[i]]), C.admin[i] && `administración ${mill(C.admin[i], 2)}`].filter(Boolean).join(" · "));
  if (C.sim[i] !== null) dato("Sus similares", `Piden en promedio ${num(C.sim_m2[i], 2)} M/m² (esta, ${num(C.precio[i] / C.m2[i], 2)}). ${C.sim_n[i]} viviendas ` +
    ["de su barrio", "a menos de 1 km", "de su comuna"][C.sim_donde[i]] + `, confianza ${["alta", "media", "baja"][C.conf[i]]}.`);
  if (C.mod_precio[i] !== null) dato("Nuestro modelo", `Estima ${mill(C.mod_precio[i])}; su rango va de ${mill(C.mod_p10[i])} a ${mill(C.mod_p90[i])}.`);
  if (C.baja[i] !== null) dato("Bajó de precio", `De ${mill(C.baja_antes[i])} a ${mill(C.precio[i])} hace ${C.baja_dias[i]} día${C.baja_dias[i] === 1 ? "" : "s"}.` + (C.n_bajadas[i] > 1 ? ` Ya son ${C.n_bajadas[i]} bajadas.` : ""));
  if (C.canon[i] !== null) dato("Si se arrienda", `Unos ${mill(C.canon[i], 1)} al mes: ${num(C.rentab[i], 1)} % bruto al año, antes de gastos. ` +
    (C.canon_zona[i] ? "No hay arriendos parecidos cerca: es una aproximación con lo que rinden las viviendas de su zona." : `Sale de ${C.arr_n[i]} arriendos parecidos y de lo que rinden las viviendas de su zona.`));
  if (c) dato("Cuota aproximada", `${mill(C.precio[i] * c.cuota, 1)} al mes en pesos` + (c.cuota_uvr ? ` o desde ${mill(C.precio[i] * c.cuota_uvr, 1)} en UVR` : "") + ` (${num(c.financiado * 100)} % a ${c.años} años).`);
  if (C.vista[i] & 1 && C.dias[i] > 120) dato("Antes de llamar", "Lleva más de 4 meses pidiendo poco. Confirme que sigue en venta y pregunte por qué no se ha vendido.");
  const s = C.similares[i], otro = enlace(C.otro_dom[i], C.otro_ruta[i]), av = [];
  if (otro) av.push(`<a href="${esc(otro)}" target="_blank" rel="noopener">También en otro portal${C.otro_precio[i] && C.otro_precio[i] !== C.precio[i] ? " a " + mill(C.otro_precio[i]) : ""} ↗</a>`);
  if (s) s.forEach(x => { const t = `Similar: ${num(x[1])} m² por ${mill(x[0])}`, u = enlace(x[2], x[3]); av.push(u ? `<a href="${esc(u)}" target="_blank" rel="noopener">${t} ↗</a>` : t); });
  return `<tr class="ficha"><td colspan="8"><dl>${p.join("")}</dl>${av.length ? `<p class="avisos">${av.join(" ")}</p>` : ""}</td></tr>`;
}

function filtrar() {
  const v = id => $(id).value, n = id => v(id) === "" ? null : +v(id);
  const zona = v("f-zona"), barrio = sinTildes(v("f-barrio").trim()), tipo = n("f-tipo"), pmin = n("f-pmin"), pmax = n("f-pmax"),
        m2 = n("f-m2"), hab = n("f-hab"), sim = n("f-sim"), mod = n("f-mod"), dias = v("f-dias") ? v("f-dias").split("-").map(Number) : null;
  const deCali = new Set(D.zonas.map((z, k) => D.municipios.includes(z) ? -1 : k));
  lista = [];
  for (let i = 0; i < C.precio.length; i++) {
    if (vista && !(C.vista[i] & vista)) continue;
    if (zona === "ciudad" ? !deCali.has(C.zona[i]) : zona !== "" && C.zona[i] !== +zona) continue;
    if (barrio && (C.barrio[i] === null || !barriosN[C.barrio[i]].includes(barrio))) continue;
    if (tipo !== null && C.tipo[i] !== tipo) continue;
    if (pmin !== null && C.precio[i] < pmin || pmax !== null && C.precio[i] > pmax) continue;
    if (m2 !== null && C.m2[i] < m2 || hab !== null && (C.hab[i] ?? 0) < hab) continue;
    if (sim !== null && (C.sim[i] ?? -1e6) < sim || mod !== null && (C.mod[i] ?? -1e6) < mod) continue;
    // «Más de 48 días» puede ser mucho más: no pasa por reciente
    if (dias && (C.dias[i] === null || C.dias[i] < dias[0] || C.dias[i] > dias[1] || C.al_menos[i] && dias[0] === 0)) continue;
    lista.push(i);
  }
  const clave = ORDENES[v("f-orden")][1];
  lista.sort((a, b) => clave(a) - clave(b) || (C.sim[b] ?? -1e6) - (C.sim[a] ?? -1e6));
  visibles = PAGINA; $("aviso").hidden = true; pintar();
}
function pintar() {
  $("cuenta").textContent = lista.length ? `${num(lista.length)} vivienda${lista.length === 1 ? "" : "s"}` : "Ninguna vivienda con estos filtros. Pruebe a quitar alguno.";
  $("filas").innerHTML = lista.slice(0, visibles).map(fila).join("");
  $("mas").hidden = lista.length <= visibles; $("excel").disabled = !lista.length;
}
function elegir(v) {
  vista = v; $("f-orden").value = PREDETERMINADO[v];
  document.querySelectorAll("#vistas button").forEach(b => b.setAttribute("aria-pressed", String(+b.dataset.v === v)));
  $("explica").textContent = {
    1: `Piden al menos un ${D.criterios.similares} % menos por m² que sus similares del barrio y un ${D.criterios.modelo} % menos que nuestro modelo. Las marcadas con «Revisar» piden tan poco que puede haber un error en el aviso. Si llevan meses publicadas, confirme primero que siguen en venta.`,
    2: `Bajaron de precio en los últimos ${D.dias_bajada} días.`,
    4: "Llevan de 4 a 12 meses publicadas y piden entre un 10 % y un 60 % más que sus similares: su propietario puede estar abierto a un precio realista.",
    0: "Todas las viviendas en venta. Use los filtros para buscar a su manera."}[v];
  filtrar();
}
async function excel() {
  const aviso = t => { $("aviso").textContent = t; $("aviso").hidden = !t; };
  if (lista.length > D.max_excel) return aviso(`El Excel admite hasta ${num(D.max_excel)} viviendas y hay ${num(lista.length)}. Filtre por zona o precio y vuelva a descargarlo.`);
  aviso(""); const b = $("excel"); b.disabled = true; b.textContent = "Preparando…";
  try {
    if (!window.XLSX) await new Promise((si, no) => { const s = document.createElement("script");
      s.src = "https://cdnjs.cloudflare.com/ajax/libs/xlsx/0.18.5/xlsx.full.min.js"; s.onload = si; s.onerror = no; document.head.append(s); });
    const r = (x, d = 0) => x === null ? null : +x.toFixed(d);
    const filas = lista.map(i => ({"Tipo": D.tipos[C.tipo[i]], "Barrio": C.barrio[i] === null ? null : D.barrios[C.barrio[i]], "Zona": C.zona[i] === null ? null : D.zonas[C.zona[i]],
      "Estrato": C.estrato[i], "Área m²": C.m2[i], "Habitaciones": C.hab[i], "Baños": C.banos[i], "Parqueaderos": C.parq[i],
      "Precio pedido (millones)": C.precio[i], "Millones por m²": r(C.precio[i] / C.m2[i], 2),
      "% bajo sus similares": C.sim[i], "Número de similares": C.sim_n[i], "Confianza": C.sim[i] === null ? null : ["Alta", "Media", "Baja"][C.conf[i]],
      "% bajo el modelo": C.mod[i], "Estimado del modelo (millones)": C.mod_precio[i], "Días publicada": C.dias[i], "¿Al menos?": C.al_menos[i] ? "Sí" : null,
      "% última bajada": C.baja[i], "Rentabilidad bruta %": C.rentab[i], "Arriendo estimado (millones)": C.canon[i], "Arriendo según": C.canon[i] === null ? null : C.canon_zona[i] ? "Solo la zona (aproximado)" : "Arriendos parecidos y la zona", "Revisar": C.ojo[i], "Aviso": enlace(C.dom[i], C.ruta[i])}));
    const h = XLSX.utils.json_to_sheet(filas), rango = XLSX.utils.decode_range(h["!ref"]), u = rango.e.c;
    for (let f = 1; f <= rango.e.r; f++) { const c = h[XLSX.utils.encode_cell({r: f, c: u})]; if (c && c.v) { c.l = {Target: c.v}; c.v = "Ver aviso"; } }
    h["!autofilter"] = {ref: h["!ref"]}; h["!cols"] = Object.keys(filas[0]).map(k => ({wch: Math.max(12, k.length + 2)})); h["!cols"][1].wch = 30; h["!cols"][2].wch = 24;
    const libro = XLSX.utils.book_new(); XLSX.utils.book_append_sheet(libro, h, "Viviendas");
    XLSX.utils.book_append_sheet(libro, XLSX.utils.aoa_to_sheet([["Datos del", D.fecha], ["Precios", "Pedidos en avisos públicos, no de cierre"], ["% bajo", "Positivo: pide menos que la referencia. Negativo: pide más"], ["Uso", "Herramienta para priorizar, no un avalúo"]]), "Notas");
    XLSX.writeFile(libro, `oportunidades_${D.fecha}.xlsx`);
  } catch { aviso("No se pudo preparar el Excel. Revise la conexión y vuelva a intentarlo."); }
  b.disabled = false; b.textContent = "Descargar en Excel";
}

fetch("datos/oportunidades.json").then(r => { if (!r.ok) throw 0; return r.json(); }).then(d => {
  D = d; C = d.col; barriosN = D.barrios.map(sinTildes);
  $("sub").innerHTML = `${esc([D.ciudad, ...D.municipios].join(", ").replace(/, ([^,]*)$/, " y $1"))} · datos del ${esc(D.fecha.split("-").reverse().join("/"))} · <a href="./">Ver los mapas</a>`;
  $("vistas").innerHTML = VISTAS.map(([t, v]) => `<button type="button" data-v="${v}">${t}<small>${num(v ? C.vista.filter(x => x & v).length : C.vista.length)}</small></button>`).join("");
  $("f-zona").innerHTML += `<option value="ciudad">Solo ${esc(D.ciudad)}</option>` + D.zonas.map((z, k) => `<option value="${k}">${esc(z)}</option>`).join("");
  $("f-tipo").innerHTML += D.tipos.map((t, k) => `<option value="${k}">${esc(t)}</option>`).join("");
  $("f-orden").innerHTML = Object.entries(ORDENES).map(([k, [t]]) => `<option value="${k}">${t}</option>`).join("");
  const c = D.credito;
  $("pie").innerHTML = "<div>Precios pedidos en avisos públicos, no de cierre. Es una herramienta para priorizar, no un avalúo: verifique siempre el inmueble y su documentación.</div>" +
    "<div>Similares: viviendas en venta del mismo tipo y estrato, con área parecida (±30 %) y hasta una habitación de diferencia. Su promedio es el valor del medio, que no se deja llevar por los avisos con precios extremos. El arriendo se estima con los que están publicados y los que salieron en los últimos 3 meses; son cánones pedidos. Hay avisos sin fecha de publicación: en ellos, «más de» cuenta desde que los vemos.</div>" +
    (c ? `<div>Cuota con las tasas promedio del crédito de vivienda: ${num(c.tasa * 100, 1)} % E.A. en pesos${c.tasa_uvr ? ` y ${num(c.tasa_uvr * 100, 1)} % E.A. + UVR` : ""}. Fuente: Superintendencia Financiera.</div>` : "");
  $("vistas").addEventListener("click", e => { const b = e.target.closest("button"); if (b) elegir(+b.dataset.v); });
  let espera; $("filtros").addEventListener("input", () => { clearTimeout(espera); espera = setTimeout(filtrar, 150); });
  $("limpiar").addEventListener("click", () => { document.querySelectorAll("#filtros input, #filtros select").forEach(x => { if (x.id !== "f-orden") x.value = ""; }); filtrar(); });
  $("excel").addEventListener("click", excel);
  $("mas").addEventListener("click", () => { visibles += PAGINA; $("filas").insertAdjacentHTML("beforeend", lista.slice(visibles - PAGINA, visibles).map(fila).join("")); $("mas").hidden = lista.length <= visibles; });
  $("filas").addEventListener("click", e => {
    const tr = e.target.closest("tr.fila"); if (!tr || e.target.closest("a")) return;
    const abierta = tr.nextElementSibling?.classList.contains("ficha"); tr.querySelector(".abrir").setAttribute("aria-expanded", String(!abierta));
    if (abierta) tr.nextElementSibling.remove(); else tr.insertAdjacentHTML("afterend", ficha(+tr.dataset.i));
  });
  elegir(1);
}).catch(() => { $("sub").textContent = "No se pudieron cargar las viviendas. Vuelva a abrir la página en unos minutos."; });
</script></body></html>"""


if __name__ == "__main__":
    a = argparse.ArgumentParser(description="Tabla de oportunidades: todas las viviendas en venta, puntuadas")
    a.add_argument("--ciudad", default="Cali")
    generar(a.parse_args().ciudad)
