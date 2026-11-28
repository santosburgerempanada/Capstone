from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ebus.model.entities import Trip


@dataclass
class Recorte:

    mantenidos: list[Trip]
    quitados: list[tuple[Trip, float]]


INDICES = ("armonica", "producto")


def recortar_viajes(trips: list[Trip], carga: dict[str, float], recorrido: dict[str, str],
                    max_simultaneos: int, indice: str = "armonica") -> Recorte:
    if indice not in INDICES:
        raise ValueError(f"indice debe ser uno de {INDICES}: {indice!r}")
    sin_carga = [t.id for t in trips if t.id not in carga]
    if sin_carga:
        raise ValueError(f"Falta la carga de {len(sin_carga)} viajes (ej.: {sin_carga[:3]})")
    sin_recorrido = [t.id for t in trips if t.id not in recorrido]
    if sin_recorrido:
        raise ValueError(f"Falta el recorrido de {len(sin_recorrido)} viajes (ej.: {sin_recorrido[:3]})")

    n = len(trips)
    orden = sorted(range(n), key=lambda i: (recorrido[trips[i].id], trips[i].start_time, trips[i].id))
    anterior = np.full(n, -1)
    siguiente = np.full(n, -1)
    for a, b in zip(orden, orden[1:]):
        if recorrido[trips[a].id] == recorrido[trips[b].id]:
            siguiente[a] = b
            anterior[b] = a
    protegido = (anterior == -1) | (siguiente == -1)

    inicio = np.array([t.start_time for t in trips])
    fin = np.array([t.end_time for t in trips])
    desde = int(inicio.min())
    conteo = np.zeros(int(fin.max()) - desde, dtype=int)
    for i in range(n):
        conteo[inicio[i] - desde:fin[i] - desde] += 1

    carga_viaje = np.array([carga[t.id] for t in trips], dtype=float)
    rango_id = np.empty(n, dtype=int)
    rango_id[sorted(range(n), key=lambda i: trips[i].id)] = np.arange(n)
    quitado = np.zeros(n, dtype=bool)
    quitados: list[tuple[Trip, float]] = []

    def importancia(idx: np.ndarray) -> np.ndarray:
        g1 = inicio[idx] - inicio[anterior[idx]]
        g2 = inicio[siguiente[idx]] - inicio[idx]
        if indice == "producto":
            return carga_viaje[idx] * g1 * g2
        suma = g1 + g2
        return np.where(suma > 0, carga_viaje[idx] * 2 * g1 * g2 / np.maximum(suma, 1), 0.0)

    while conteo.max() > max_simultaneos:
        k = int(conteo.argmax())
        m = desde + k
        candidatos = np.flatnonzero((inicio <= m) & (fin > m) & ~quitado & ~protegido)
        if len(candidatos) == 0:
            raise ValueError(
                f"En el minuto {m} hay {conteo[k]} viajes en curso (máximo {max_simultaneos}) y todos son la primera o "
                "la última salida de su recorrido: no se puede quitar ninguno"
            )
        imp = importancia(candidatos)
        j = np.lexsort((rango_id[candidatos], imp))[0]
        elegido = int(candidatos[j])

        quitado[elegido] = True
        quitados.append((trips[elegido], float(imp[j])))
        conteo[inicio[elegido] - desde:fin[elegido] - desde] -= 1
        a, b = anterior[elegido], siguiente[elegido]
        siguiente[a] = b
        anterior[b] = a

    return Recorte(mantenidos=[t for i, t in enumerate(trips) if not quitado[i]], quitados=quitados)
