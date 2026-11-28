from __future__ import annotations

import json
import math
import os
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import pandas as pd

from ebus.config import load_config
from ebus.data.build_instance import build_instance
from ebus.evaluation.metrics import peak_concurrent_trips
from ebus.evaluation.resultados import RAIZ, _version_del_codigo
from ebus.sensibilidad.carga import carga_de_viajes
from ebus.sensibilidad.recorte import recortar_viajes


def _ruta(texto: str | Path) -> Path:
    ruta = Path(texto)
    return ruta if ruta.is_absolute() else RAIZ / ruta


def _para_config(ruta: Path) -> str:
    ruta = ruta.resolve()
    try:
        return ruta.relative_to(RAIZ.resolve()).as_posix()
    except ValueError:
        return ruta.as_posix()


def _hhmm(minutos: int) -> str:
    return f"{minutos // 60:02d}:{minutos % 60:02d}"


def maximo_simultaneos(flota: int, margen_deadheads: float) -> int:
    return math.floor(flota / (1 + margen_deadheads))


def recortar_instancia(config_path: str | Path, flota: int, max_simultaneos: int | None = None,
                       raiz_salida: str | Path | None = None) -> dict:
    config_path = Path(config_path)
    raiz_salida = Path(raiz_salida) if raiz_salida is not None else RAIZ
    cfg = load_config(config_path)
    margen = cfg["flota_insuficiente"]["margen_deadheads"]
    indice = cfg["flota_insuficiente"].get("indice", "armonica")
    if max_simultaneos is None:
        max_simultaneos = maximo_simultaneos(flota, margen)
    nombre = f"{cfg['case']['name']}-B{flota}"

    inst = build_instance(cfg)
    archivo_viajes = _ruta(cfg["data"]["trips_file"])
    todos = pd.read_csv(archivo_viajes, dtype=str)
    ids = {t.id for t in inst.trips}
    filas = todos[todos.viaje_id.isin(ids)].assign(dep_s=lambda d: d.dep_s.astype(int))

    cargas = carga_de_viajes(filas, _ruta(cfg["data"]["gtfs_dir"]), cfg["importancia"]).set_index("viaje_id")
    recorte = recortar_viajes(inst.trips, cargas.carga.to_dict(), cargas.recorrido.to_dict(), max_simultaneos,
                              indice)
    quitados = {t.id for t, _ in recorte.quitados}

    salida_viajes = raiz_salida / Path(cfg["data"]["trips_file"]).parent / "recortes" / f"{nombre}.csv"
    salida_viajes.parent.mkdir(parents=True, exist_ok=True)
    todos[~todos.viaje_id.isin(quitados)].to_csv(salida_viajes, index=False)

    salida_config = raiz_salida / "config" / "instances" / f"{nombre}.yaml"
    salida_config.parent.mkdir(parents=True, exist_ok=True)
    padre = Path(os.path.relpath(config_path.resolve(), salida_config.parent.resolve())).as_posix()
    salida_config.write_text(
        f"# {cfg['case']['name']} con una flota de {flota} buses: sin los {len(quitados)} viajes que quitó el recorte del\n"
        f"# experimento S2 (máximo {max_simultaneos} viajes en curso a la vez; docs/metodos/flota_insuficiente.md).\n"
        f"# Generada por scripts/recortar_flota.py; viajes quitados en results/{nombre}/quitados.csv.\n"
        f"extends: {padre}\n\n"
        f"case:\n  name: {nombre}\n\n"
        f"data:\n  trips_file: {_para_config(salida_viajes)}\n",
        encoding="utf-8",
    )

    carpeta = raiz_salida / "results" / nombre
    carpeta.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{
        "orden": k, "viaje_id": t.id, "recorrido": cargas.recorrido[t.id], "route_id": t.route_id,
        "hora_salida": _hhmm(t.start_time), "hora_llegada": _hhmm(t.end_time),
        "carga": round(float(cargas.carga[t.id]), 4), "importancia": round(importancia, 4),
    } for k, (t, importancia) in enumerate(recorte.quitados, 1)]).to_csv(carpeta / "quitados.csv", index=False)

    punta_antes, minuto_antes = peak_concurrent_trips(inst)
    punta_despues, minuto_despues = peak_concurrent_trips(replace(inst, trips=recorte.mantenidos))
    resumen = {
        "instancia": nombre,
        "instancia_original": cfg["case"]["name"],
        "fecha": datetime.now().isoformat(timespec="seconds"),
        "codigo": _version_del_codigo(),
        "flota": flota,
        "margen_deadheads": margen,
        "indice": indice,
        "max_simultaneos": max_simultaneos,
        "viajes_originales": len(inst.trips),
        "viajes_quitados": len(quitados),
        "viajes_que_quedan": len(recorte.mantenidos),
        "punta_original": {"viajes_simultaneos": punta_antes, "hora": _hhmm(minuto_antes % (24 * 60))},
        "punta_recortada": {"viajes_simultaneos": punta_despues, "hora": _hhmm(minuto_despues % (24 * 60))},
        "archivos": {"viajes": _para_config(salida_viajes), "config": _para_config(salida_config),
                     "quitados": _para_config(carpeta / "quitados.csv")},
    }
    (carpeta / "recorte.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")
    return resumen
