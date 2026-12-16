"""
Arriendo estimado y rentabilidad bruta de avisos de venta (bloque E3).

Para cada aviso de venta busca ARRIENDOS comparables con el mismo criterio que la alerta
(src/oportunidades.py): mismo tipo y estrato, área ±30%, ±1 habitación; en su barrio oficial,
a menos de 1 km o en su comuna.

    canon estimado     = mediana del canon/m² de los comparables × área del aviso
    rentabilidad bruta = canon estimado × 12 ÷ precio de venta

Arriendos que no sirven de comparable (otro mercado, con canon más alto):
  - amoblados: amenidad "Amoblado" o "amoblado/amueblado" en la descripción
  - por días, temporada o vacacional (en la descripción)

Desde el 16-dic cuentan también los que salieron del mercado en los últimos DIAS_RETIRADOS días (`activo` False):
duran ~26 días publicados, así que son tantos como los activos, y su canon es el último que se pidió antes de salir. No
son oferta: lo que cuenta arriendos disponibles filtra por `activo`.

Son cánones PEDIDOS, no pagados, y la rentabilidad es bruta: no descuenta administración,
impuestos, vacancia ni comisiones.

Rentabilidad típica (con_tipica, para el informe de captación): cuando no hay arriendos similares, el canon
sale de la rentabilidad bruta típica de las viviendas en venta del mismo tipo cerca (a menos de 2 km; si no,
del mismo estrato; si no, de la ciudad) × el precio de venta que estima el modelo (src/modelo_precio.py).
Con arriendos similares, se promedian los dos cánones. Medido el 7-nov con arriendos reales a los que se les
estimó el canon sin mirarlo (Cali y alrededores, 1.951; Bogotá y la Sabana, 10.769), error mediano:
  - con similares:  similares 15% · 14%  →  promedio con la típica 13% · 12%
  - sin similares (el 32% y el 10% de los arriendos): típica 23% · 21% (antes no había canon)
Rangos (la mitad central del canon real ÷ el estimado en esa prueba): típica 0,79–1,17; promedio 0,86–1,10.

Uso:
    python -m src.rentabilidad --ciudad Cali    # → reports/rentabilidad/cali_<fecha>.csv + resumen
"""
from __future__ import annotations
import argparse
import re

import numpy as np
import pandas as pd

from src import fuente_http, zonas
from src.config import BASE_DIR
from src.consolidar import rutas
from src.oportunidades import TIPOS, _comparables, barrios_por_avisos
from src.viz_map import limpiar_ciudad

OUT_DIR = BASE_DIR / "reports" / "rentabilidad"
MIN_COMPS = 5           # arriendos comparables mínimos (hay ~6 veces menos arriendos que ventas)
CANON_MIN = 300_000     # menos que esto es un error o una habitación
DIAS_RETIRADOS = 90     # los que salieron hace menos que esto también sirven de comparable
_AMOBLADO = re.compile(r"\bamoblad|\bamueblad", re.I)
_TEMPORAL = re.compile(r"por d[ií]as|por noche|temporada|vacacion|airbnb|\bturist", re.I)


def disponible() -> bool:
    """¿Hay estado de arriendos en disco? (src/consolidar.py --raiz arriendo)"""
    return rutas("arriendo").avisos.exists()


def motivo_exclusion(a: pd.DataFrame) -> pd.Series:
    """Por qué un arriendo no sirve de comparable ('amoblado' | 'temporal'), o None."""
    texto = a["Descripcion"].fillna("")
    amoblado = a["Amenidades"].fillna("").str.contains("Amoblado") | texto.str.contains(_AMOBLADO)
    temporal = texto.str.contains(_TEMPORAL)
    return pd.Series(np.select([temporal, amoblado], ["temporal", "amoblado"], default=None),
                     index=a.index)


def arriendos(ciudad: str) -> pd.DataFrame:
    """Arriendos de vivienda de la ciudad, limpios, con zona oficial y `motivo_exclusion`: los activos y los retirados
    hace poco (`activo` dice cuál es cuál). `precio_m2` es el canon por m²."""
    activos = fuente_http.dataset_activo("arriendo").assign(activo=True)
    salidos = fuente_http.dataset_activo("arriendo", retirados=True).assign(activo=False)
    if len(salidos):
        salidos = salidos[salidos["fecha_baja"] >= salidos["fecha_baja"].max() - pd.Timedelta(days=DIAS_RETIRADOS)]
    todos = pd.concat([activos, salidos.sort_values("fecha_baja", ascending=False)], ignore_index=True)
    a = limpiar_ciudad(todos, ciudad, precio_min=CANON_MIN)
    for municipio in zonas.EXTENSION.get(ciudad, []):        # Jamundí y Yumbo con Cali (E10): sus barrios del portal
        try:
            a = pd.concat([a, barrios_por_avisos(limpiar_ciudad(todos, municipio, precio_min=CANON_MIN), municipio)[0]],
                          ignore_index=True)
        except ValueError:                                  # sin arriendos válidos allí
            pass
    a = a[a["Tipo_propiedad"].isin(TIPOS)].copy()
    for c in ["Estrato", "Habitaciones"]:
        a[c] = pd.to_numeric(a[c], errors="coerce")
    a["motivo_exclusion"] = motivo_exclusion(a)
    # Un retirado que es el mismo inmueble que otro arriendo (vuelto a publicar): un solo voto, el del más reciente
    ficha = pd.DataFrame({"p": a["Precio"].round(), "m": a["Area_m2"].round(), "h": a["Habitaciones"],
                          "y": a["Latitud"].round(2), "x": a["Longitud"].round(2), "t": a["Tipo_propiedad"]})
    return a[a["activo"] | ~ficha.duplicated()].reset_index(drop=True)


def estimar(ventas: pd.DataFrame, arr: pd.DataFrame, minimo: int = MIN_COMPS) -> pd.DataFrame:
    """Agrega a cada aviso de venta su canon estimado y su rentabilidad bruta (con rango p25–p75)."""
    pool = arr[arr["motivo_exclusion"].isna()]
    filas = []
    for _, c in ventas.iterrows():
        comps, nivel = _comparables(c, pool, minimo)
        f = {"nivel_arr": nivel, "n_arr": len(comps) if nivel else 0}
        if nivel:
            m2 = comps["precio_m2"]
            f.update(canon_m2=m2.median(), canon_est=m2.median() * c["Area_m2"],
                     rentab_bruta=m2.median() * c["Area_m2"] * 12 / c["Precio"],
                     rentab_p25=m2.quantile(.25) * c["Area_m2"] * 12 / c["Precio"],
                     rentab_p75=m2.quantile(.75) * c["Area_m2"] * 12 / c["Precio"])
        filas.append(f)
    cols = ["nivel_arr", "n_arr", "canon_m2", "canon_est", "rentab_bruta", "rentab_p25", "rentab_p75",
            "confianza_arr"]
    est = pd.DataFrame(filas, index=ventas.index).reindex(columns=cols)
    # Misma escala que los comparables de venta: barrio con 10 o más → alta; comuna → baja
    est["confianza_arr"] = np.select(
        [(est["nivel_arr"] == "barrio") & (est["n_arr"] >= 10), est["nivel_arr"] == "comuna",
         est["nivel_arr"].notna()], ["Alta", "Baja", "Media"], default=None)
    return ventas.drop(columns=cols, errors="ignore").join(est)


MIN_TIPICA = 10             # ventas con rentabilidad estimada para dar una típica
RADIO_TIPICA_KM = 2
MAX_VENTAS_TIPICA = 300     # las más cercanas (o una muestra): basta para la mediana y es rápido
RANGO_TIPICA = (0.79, 1.17)  # mitad central del canon real ÷ estimado sin similares (prueba del 7-nov)
RANGO_MEZCLA = (0.86, 1.10)  # ídem, con similares, promediando los dos


def tipica(c: pd.Series, ventas: pd.DataFrame, arr: pd.DataFrame) -> tuple[float, str, int, str] | None:
    """(rentabilidad bruta típica, dónde, cuántas ventas, nota) de las viviendas en venta como `c` (mismo tipo): la
    mediana de la rentabilidad por arriendos similares de las ventas a menos de RADIO_TIPICA_KM; si no llegan a
    MIN_TIPICA, las de su estrato; si no, las de la zona. Donde hay tan pocos arriendos que ninguna venta tiene
    similares (Girardot: 21), el canon/m² mediano de los arriendos del tipo ÷ el precio/m² mediano de las ventas
    (prueba del 7-nov: 23–26% de error, frente a 21–23%). None si ni eso."""
    V = ventas[(ventas["Tipo_propiedad"] == c["Tipo_propiedad"]) & (ventas["id_inmueble"] != c.get("id_inmueble"))]
    V = V[V["Precio"] > 0]
    niveles = []
    if pd.notna(c.get("Latitud")):
        km = np.hypot((V["Latitud"] - c["Latitud"]) * 110.54,
                      (V["Longitud"] - c["Longitud"]) * 111.32 * np.cos(np.radians(c["Latitud"])))
        niveles.append((V.assign(_km=km)[km <= RADIO_TIPICA_KM].nsmallest(MAX_VENTAS_TIPICA, "_km"),
                        f"a menos de {RADIO_TIPICA_KM} km"))
    if pd.notna(c.get("Estrato")):
        e = V[V["Estrato"] == c["Estrato"]]
        niveles.append((e.sample(min(len(e), MAX_VENTAS_TIPICA), random_state=0), f"de estrato {c['Estrato']:.0f}"))
    niveles.append((V.sample(min(len(V), MAX_VENTAS_TIPICA), random_state=0), "de la zona"))
    for grupo, donde in niveles:
        if len(grupo) < MIN_TIPICA:
            continue
        r = estimar(grupo, arr)["rentab_bruta"]
        r = r[r.between(0.01, 0.3)]
        if len(r) >= MIN_TIPICA:
            return float(r.median()), donde, len(r), ""
    R = arr[arr["motivo_exclusion"].isna() & (arr["Tipo_propiedad"] == c["Tipo_propiedad"])]
    if len(R) >= MIN_COMPS and len(V) >= MIN_TIPICA:
        rentab = float(R["precio_m2"].median() * 12 / V["precio_m2"].median())
        if 0.01 <= rentab <= 0.3:
            return rentab, "de la zona", len(V), f"; hay solo {len(R)} arriendos parecidos en la zona"
    return None


def con_tipica(r: pd.Series, venta_modelo: float, ventas: pd.DataFrame, arr: pd.DataFrame) -> pd.Series:
    """Completa el arriendo de `r` (una fila de estimar(), con su `Precio`) con la rentabilidad típica × el precio
    de venta que estima el modelo (`venta_modelo`): sin arriendos similares el canon sale de ahí (`metodo_arr`
    'tipica', confianza baja); con ellos se promedian los dos cánones ('mezcla'). Rango calibrado (RANGO_*).
    Sin típica, queda como estaba ('similares' o vacío)."""
    r = r.copy()
    r["metodo_arr"] = "similares" if pd.notna(r.get("nivel_arr")) else None
    t = tipica(r, ventas, arr) if pd.notna(venta_modelo) else None
    if t is None:
        return r
    r["rentab_tipica"], r["donde_tipica"], r["n_tipica"], r["nota_tipica"] = t
    canon_t = venta_modelo * t[0] / 12
    if pd.notna(r.get("canon_est")):
        canon, rango, r["metodo_arr"] = np.sqrt(r["canon_est"] * canon_t), RANGO_MEZCLA, "mezcla"
    else:
        canon, rango, r["metodo_arr"], r["confianza_arr"] = canon_t, RANGO_TIPICA, "tipica", "Baja"
    r["canon_est"] = canon
    r["rentab_bruta"] = canon * 12 / r["Precio"]
    r["rentab_p25"], r["rentab_p75"] = (canon * f * 12 / r["Precio"] for f in rango)
    r["canon_p25"], r["canon_p75"] = (canon * f for f in rango)
    return r


def con_tipicas(v: pd.DataFrame) -> pd.DataFrame:
    """`con_tipica` para todo un mercado de una vez (src/tabla.py): `v` son todas las viviendas en venta, ya con
    estimar() y con el precio del modelo (`modelo_precio`). La típica de cada una es la mediana de la rentabilidad de
    las de su tipo a menos de RADIO_TIPICA_KM (sin ella; si no llegan a MIN_TIPICA, las de su estrato). Mismas reglas:
    con similares, la media geométrica de los dos cánones ('mezcla'); sin ellos, el de la típica ('tipica', confianza
    baja). La rentabilidad, al precio que pide cada una."""
    from scipy.spatial import cKDTree
    v = v.copy()
    r = v["rentab_bruta"].where(v["rentab_bruta"].between(0.01, 0.3))
    tip = pd.Series(np.nan, index=v.index)
    for _, g in v.groupby("Tipo_propiedad"):
        con = g[r[g.index].notna()]
        por_estrato = r[con.index].groupby(con["Estrato"]).agg(["median", "size"])
        tip[g.index] = g["Estrato"].map(por_estrato.loc[por_estrato["size"] >= MIN_TIPICA, "median"]).to_numpy()
        con, sitio = con.dropna(subset=["Latitud"]), g.dropna(subset=["Latitud"])
        if len(con) < MIN_TIPICA or sitio.empty:
            continue
        km = lambda d: np.c_[d["Latitud"] * 110.54, d["Longitud"] * 111.32 * np.cos(np.radians(sitio["Latitud"].median()))]
        valores, propio = r[con.index].to_numpy(), {i: k for k, i in enumerate(con.index)}
        for i, cerca in zip(sitio.index, cKDTree(km(con)).query_ball_point(km(sitio), RADIO_TIPICA_KM)):
            cerca = [k for k in cerca if k != propio.get(i)]
            if len(cerca) >= MIN_TIPICA:
                tip[i] = np.median(valores[cerca])
    canon_t = v["modelo_precio"] * tip / 12
    similares = v["canon_est"].notna()
    v["rentab_tipica"] = tip
    v["metodo_arr"] = np.select([similares & canon_t.notna(), similares, canon_t.notna()],
                                ["mezcla", "similares", "tipica"], default=None)
    v["canon_est"] = np.sqrt(v["canon_est"] * canon_t).where(v["metodo_arr"] == "mezcla", v["canon_est"].fillna(canon_t))
    v.loc[v["metodo_arr"] == "tipica", "confianza_arr"] = "Baja"
    v["rentab_bruta"] = v["canon_est"] * 12 / v["Precio"]
    return v


def texto(r: pd.Series) -> str | None:
    """'Arriendo estimado $2,3 M/mes → rentabilidad bruta 7,2% (rango 6,1–8,4%) · 12 arriendos
    similares en el barrio · confianza alta'; None si no hay arriendos comparables."""
    if pd.isna(r.get("nivel_arr")):
        return None
    donde = {"barrio": "en el barrio", "1 km": "a menos de 1 km",
             "comuna": f"en la comuna {r['comuna']}"}[r["nivel_arr"]]
    pct = lambda x: f"{x * 100:.1f}".replace(".", ",")
    canon = f"{r['canon_est'] / 1e6:.1f}".replace(".", ",")
    return (f"Arriendo estimado ${canon} M/mes → rentabilidad bruta {pct(r['rentab_bruta'])}% "
            f"(rango {pct(r['rentab_p25'])}–{pct(r['rentab_p75'])}%) · {r['n_arr']:.0f} arriendos similares "
            f"{donde} · confianza {r['confianza_arr'].lower()}")


def main() -> None:
    p = argparse.ArgumentParser(description="Arriendo estimado y rentabilidad bruta de los avisos de venta")
    p.add_argument("--ciudad", default="Cali")
    p.add_argument("--minimo", type=int, default=MIN_COMPS, help="arriendos comparables mínimos")
    args = p.parse_args()

    arr = arriendos(args.ciudad)
    ventas = limpiar_ciudad(fuente_http.dataset_activo("venta"), args.ciudad)
    ventas = ventas[ventas["Tipo_propiedad"].isin(TIPOS)].copy()
    for c in ["Estrato", "Habitaciones"]:
        ventas[c] = pd.to_numeric(ventas[c], errors="coerce")
    est = estimar(ventas, arr, args.minimo)

    excl = arr["motivo_exclusion"].value_counts().to_dict()
    con = est[est["nivel_arr"].notna()]
    print(f"{args.ciudad}: {len(arr):,} arriendos de vivienda ({len(arr) - sum(excl.values()):,} usables; "
          f"excluidos {excl}) · {len(est):,} avisos de venta")
    print(f"Con arriendo estimado: {len(con):,} ({len(con) / max(len(est), 1):.0%}) · por nivel: "
          f"{est['nivel_arr'].value_counts(dropna=False).to_dict()} · confianza: "
          f"{con['confianza_arr'].value_counts().to_dict()}")
    print("Cobertura por tipo:", est.groupby("Tipo_propiedad")["nivel_arr"].apply(lambda s: f"{s.notna().mean():.0%}").to_dict())
    print(f"Rentabilidad bruta mediana: {con['rentab_bruta'].median():.1%} "
          f"(p25 {con['rentab_bruta'].quantile(.25):.1%} · p75 {con['rentab_bruta'].quantile(.75):.1%})")
    print("\nPor tipo y estrato (mediana · avisos):")
    print(con.groupby(["Tipo_propiedad", "Estrato"])["rentab_bruta"].agg(["median", "size"])
             .query("size >= 20").round(3).to_string())

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fecha = pd.Timestamp.now().strftime("%Y-%m-%d")
    cols = ["id_inmueble", "Tipo_propiedad", "barrio_oficial", "comuna", "Estrato", "Area_m2", "Habitaciones",
            "Precio", "nivel_arr", "n_arr", "confianza_arr", "canon_m2", "canon_est", "rentab_bruta",
            "rentab_p25", "rentab_p75", "URL detalle"]
    destino = OUT_DIR / f"{args.ciudad.lower()}_{fecha}.csv"
    est[[c for c in cols if c in est]].to_csv(destino, index=False)
    print(f"\n✅ {destino.relative_to(BASE_DIR)}")


if __name__ == "__main__":
    main()
