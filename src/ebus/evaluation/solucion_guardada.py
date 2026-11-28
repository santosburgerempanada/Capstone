from __future__ import annotations

import math
import os
import pickle
from datetime import datetime
from pathlib import Path

from ebus.evaluation.feasibility import check_solution
from ebus.evaluation.resultados import _version_del_codigo
from ebus.model.cost import evaluate
from ebus.model.entities import Instance, Solution

_FORMATO = "ebus-solucion-v1"


class SolucionIncompatible(ValueError):
    pass


def guardar_solucion(sol: Solution, inst: Instance, path: str | Path, meta: dict | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    costo = evaluate(sol, inst).total
    contenido = {
        "formato": _FORMATO,
        "meta": {
            **(meta or {}),
            **_version_del_codigo(),
            "fecha": datetime.now().isoformat(timespec="seconds"),
            "buses": sol.n_buses,
            "viajes": len(inst.trips),
            "costo": costo,
        },
        "solucion": sol,
    }
    temporal = path.with_name(path.name + ".tmp")
    with temporal.open("wb") as f:
        pickle.dump(contenido, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(temporal, path)
    return path


def leer_meta(path: str | Path) -> dict:
    return _leer(path)["meta"]


def cargar_solucion(path: str | Path, inst: Instance) -> Solution:
    contenido = _leer(path)
    sol: Solution = contenido["solucion"]
    meta = contenido["meta"]

    por_id = {t.id: t for t in inst.trips}
    guardados = [t for c in sol.chains for t in c.trips] + list(sol.unassigned)
    ajenos = [t.id for t in guardados if t.id not in por_id]
    distintos = [t.id for t in guardados if t.id in por_id and t != por_id[t.id]]
    if ajenos or distintos:
        raise SolucionIncompatible(
            f"{path}: {len(ajenos)} viajes no están en la instancia y {len(distintos)} tienen otros datos "
            f"(ej.: {(ajenos + distintos)[:3]}). La solución es de otro archivo de viajes."
        )
    for cadena in sol.chains:
        cadena.trips = [por_id[t.id] for t in cadena.trips]
    sol.unassigned = [por_id[t.id] for t in sol.unassigned]

    costo = evaluate(sol, inst).total
    if not math.isclose(costo, meta["costo"], rel_tol=1e-9, abs_tol=1e-6):
        raise SolucionIncompatible(
            f"{path}: el costo recalculado ({costo:.2f}) no es el guardado ({meta['costo']:.2f}). "
            "La instancia tiene otros parámetros (costos, tarifas, batería) o cambió el cálculo del costo."
        )
    violaciones = check_solution(sol, inst)
    if violaciones:
        raise SolucionIncompatible(f"{path}: la solución no pasa el validador con esta instancia: {violaciones[:3]}")
    sol.cost = costo
    return sol


def _leer(path: str | Path) -> dict:
    with Path(path).open("rb") as f:
        contenido = pickle.load(f)
    if not isinstance(contenido, dict) or contenido.get("formato") != _FORMATO:
        raise SolucionIncompatible(f"{path} no es una solución guardada con guardar_solucion ({_FORMATO}).")
    return contenido
