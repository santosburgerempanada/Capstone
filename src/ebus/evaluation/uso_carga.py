import numpy as np
import pandas as pd


def perfil_de_carga(cargas: pd.DataFrame, deposito) -> pd.DataFrame:
    propias = cargas[cargas["deposito"].astype(str) == str(deposito)]
    propias = propias[propias["fin_min"] > propias["inicio_min"]]
    if propias.empty:
        return pd.DataFrame({"minuto": [], "cargadores": [], "potencia_kw": []})
    t0, t1 = int(propias["inicio_min"].min()), int(propias["fin_min"].max())
    cargadores = np.zeros(t1 - t0 + 1, dtype=np.int64)
    potencia = np.zeros(t1 - t0 + 1)
    np.add.at(cargadores, propias["inicio_min"].to_numpy(dtype=int) - t0, 1)
    np.add.at(cargadores, propias["fin_min"].to_numpy(dtype=int) - t0, -1)
    np.add.at(potencia, propias["inicio_min"].to_numpy(dtype=int) - t0, propias["potencia_kw"].to_numpy(dtype=float))
    np.add.at(potencia, propias["fin_min"].to_numpy(dtype=int) - t0, -propias["potencia_kw"].to_numpy(dtype=float))
    return pd.DataFrame({"minuto": np.arange(t0, t1), "cargadores": np.cumsum(cargadores)[:-1],
                         "potencia_kw": np.round(np.cumsum(potencia)[:-1], 6)})


def resumen_uso_de_carga(cargas: pd.DataFrame, depositos: list[dict]) -> pd.DataFrame:
    filas = []
    for d in depositos:
        perfil = perfil_de_carga(cargas, d["id"])
        n = int((cargas["deposito"].astype(str) == str(d["id"])).sum())
        if perfil.empty:
            filas.append({"deposito": str(d["id"]), "cargas": n, "cargadores_limite": d["cargadores"],
                          "cargadores_max": 0, "minuto_cargadores_max": None, "cargadores_uso": 0.0,
                          "minutos_en_limite_cargadores": 0, "potencia_limite_kw": d["potencia_kw"],
                          "potencia_max_kw": 0.0, "minuto_potencia_max": None, "potencia_uso": 0.0,
                          "minutos_en_limite_potencia": 0})
            continue
        i_c, i_p = int(perfil["cargadores"].idxmax()), int(perfil["potencia_kw"].idxmax())
        filas.append({
            "deposito": str(d["id"]), "cargas": n,
            "cargadores_limite": d["cargadores"],
            "cargadores_max": int(perfil["cargadores"].iloc[i_c]),
            "minuto_cargadores_max": int(perfil["minuto"].iloc[i_c]),
            "cargadores_uso": perfil["cargadores"].iloc[i_c] / d["cargadores"],
            "minutos_en_limite_cargadores": int((perfil["cargadores"] >= d["cargadores"]).sum()),
            "potencia_limite_kw": d["potencia_kw"],
            "potencia_max_kw": float(perfil["potencia_kw"].iloc[i_p]),
            "minuto_potencia_max": int(perfil["minuto"].iloc[i_p]),
            "potencia_uso": perfil["potencia_kw"].iloc[i_p] / d["potencia_kw"],
            "minutos_en_limite_potencia": int((perfil["potencia_kw"] >= d["potencia_kw"] - 1e-6).sum()),
        })
    return pd.DataFrame(filas)
