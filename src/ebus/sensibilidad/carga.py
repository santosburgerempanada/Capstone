from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

_M_POR_GRADO_LAT = 110540.0
_M_POR_GRADO_LON_ECUADOR = 111320.0


def buses_por_hora(viajes: pd.DataFrame) -> dict[tuple[int, str], float]:
    hora = (viajes.dep_s // 3600 % 24).astype(int).rename("hora")
    conteo = viajes.groupby([hora, viajes.route_id]).size()
    return {(int(h), str(ruta)): n / 2 for (h, ruta), n in conteo.items()}


def _a_metros(lat: np.ndarray, lon: np.ndarray, lat0: float) -> np.ndarray:
    return np.c_[np.asarray(lon) * _M_POR_GRADO_LON_ECUADOR * np.cos(np.radians(lat0)), np.asarray(lat) * _M_POR_GRADO_LAT]


def rutas_cercanas(paradas_por_plantilla: dict[str, list[str]], ruta_por_plantilla: dict[str, str],
                   coordenadas: pd.DataFrame, radio_m: float) -> dict[str, set[str]]:
    rutas_de_parada: dict[str, set[str]] = {}
    for plantilla, paradas in paradas_por_plantilla.items():
        for parada in paradas:
            rutas_de_parada.setdefault(parada, set()).add(ruta_por_plantilla[plantilla])

    xy_por_id = coordenadas.set_index("stop_id")
    usadas = sorted(p for p in rutas_de_parada if p in xy_por_id.index)
    if not usadas:
        return {}
    lat = xy_por_id.loc[usadas, "lat"].to_numpy(dtype=float)
    lon = xy_por_id.loc[usadas, "lon"].to_numpy(dtype=float)
    xy = _a_metros(lat, lon, lat.mean())
    cercanas = cKDTree(xy).query_ball_point(xy, radio_m)
    return {usadas[i]: set().union(*(rutas_de_parada[usadas[j]] for j in vecinas))
            for i, vecinas in enumerate(cercanas)}


def alimenta_metro(paradas: pd.DataFrame, estaciones: pd.DataFrame, radio_m: float) -> set[str]:
    if paradas.empty or estaciones.empty:
        return set()
    lat0 = float(paradas.lat.mean())
    xy_paradas = _a_metros(paradas.lat.to_numpy(dtype=float), paradas.lon.to_numpy(dtype=float), lat0)
    xy_estaciones = _a_metros(estaciones.lat.to_numpy(dtype=float), estaciones.lon.to_numpy(dtype=float), lat0)
    distancia, _ = cKDTree(xy_estaciones).query(xy_paradas)
    return set(paradas.stop_id[distancia <= radio_m])


def valor_parada(ruta: str, hora: int, rutas_cerca: set[str], buses: dict[tuple[int, str], float], alimenta: bool,
                 params: dict) -> float:
    completa = params["buses_hora_alternativa_completa"]
    alternativas = sum(min(1.0, buses.get((hora, otra), 0.0) / completa) for otra in rutas_cerca if otra != ruta)
    valor = 1.0 - params["reduccion_maxima"] * min(1.0, alternativas / params["saturacion_alternativas"])
    return valor * params["factor_metro"] if alimenta else valor


def _factor_por_hora(tramos: list[dict]) -> list[float]:
    def minutos(hhmm: str) -> int:
        h, m = hhmm.split(":")
        return int(h) * 60 + int(m)

    factores = []
    for hora in range(24):
        tramo = [t for t in tramos if minutos(t["desde"]) <= hora * 60 < minutos(t["hasta"])]
        if len(tramo) != 1:
            raise ValueError(f"La hora {hora:02d}:00 cae en {len(tramo)} tramos de importancia.factor_horario (debe ser 1)")
        factores.append(float(tramo[0]["factor"]))
    return factores


def carga_de_viajes(viajes: pd.DataFrame, gtfs_dir: str | Path, params: dict) -> pd.DataFrame:
    gtfs_dir = Path(gtfs_dir)
    plantillas = set(viajes.trip_id_ventana)
    factor = _factor_por_hora(params["factor_horario"])

    trips = pd.read_csv(gtfs_dir / "trips.txt", dtype=str, usecols=["trip_id", "route_id", "direction_id"])
    trips = trips[trips.trip_id.isin(plantillas)].set_index("trip_id")
    st = pd.read_csv(gtfs_dir / "stop_times.txt", dtype={"trip_id": str, "stop_id": str},
                     usecols=["trip_id", "stop_id", "stop_sequence"])
    st = st[st.trip_id.isin(plantillas)].sort_values(["trip_id", "stop_sequence"])
    paradas_por_plantilla = st.groupby("trip_id").stop_id.apply(list).to_dict()
    faltan = sorted((plantillas - set(trips.index)) | (plantillas - set(paradas_por_plantilla)))
    if faltan:
        raise ValueError(f"{len(faltan)} plantillas sin datos en trips.txt o sin paradas en stop_times.txt "
                         f"(ej.: {faltan[:3]})")

    stops = pd.read_csv(gtfs_dir / "stops.txt", dtype={"stop_id": str, "location_type": str},
                        usecols=["stop_id", "stop_lat", "stop_lon", "location_type"])
    stops = stops.rename(columns={"stop_lat": "lat", "stop_lon": "lon"}).dropna(subset=["lat", "lon"])
    usadas = stops[stops.stop_id.isin(set(st.stop_id))]
    estaciones = stops[stops.location_type == "1"]

    buses = buses_por_hora(viajes)
    cerca = rutas_cercanas(paradas_por_plantilla, trips.route_id.to_dict(), usadas, params["radio_alternativas_m"])
    metro = alimenta_metro(usadas, estaciones, params["radio_metro_m"])

    memoria: dict[tuple[str, int], float] = {}

    def carga(plantilla: str, hora: int) -> float:
        if (plantilla, hora) not in memoria:
            ruta = trips.route_id[plantilla]
            suma = sum(valor_parada(ruta, hora, cerca[p], buses, p in metro, params)
                       for p in paradas_por_plantilla[plantilla] if p in cerca)
            memoria[plantilla, hora] = suma * factor[hora]
        return memoria[plantilla, hora]

    horas = (viajes.dep_s // 3600 % 24).astype(int)
    rutas = trips.route_id[viajes.trip_id_ventana].to_numpy()
    sentidos = trips.direction_id[viajes.trip_id_ventana].to_numpy()
    return pd.DataFrame({
        "viaje_id": viajes.viaje_id.to_numpy(),
        "carga": [carga(t, h) for t, h in zip(viajes.trip_id_ventana, horas)],
        "recorrido": [f"{r}|{d}" for r, d in zip(rutas, sentidos)],
    })
