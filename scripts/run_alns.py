import argparse
import time
from pathlib import Path

from ebus.baseline.greedy_construction import build_baseline_solution
from ebus.config import load_config
from ebus.data.build_instance import build_instance
from ebus.evaluation.feasibility import check_solution
from ebus.evaluation.resultados import guardar_corrida, guardar_historia, variante_por_defecto
from ebus.evaluation.solucion_guardada import cargar_solucion, guardar_solucion, leer_meta
from ebus.heuristics.alns import run_alns
from ebus.model.cost import evaluate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--iteraciones", type=int, default=None, help="reemplaza alns.max_iterations de la config")
    parser.add_argument("--semilla", type=int, default=None, help="reemplaza alns.seed de la config")
    parser.add_argument("--experimento", required=True,
                        help="identificador del experimento, p. ej. E2-dmax (ver results/<instancia>/README.md)")
    parser.add_argument("--variante", default=None,
                        help="nombre de la variante (por defecto, el de la config sin el de la instancia)")
    parser.add_argument("--filtro", action="store_true",
                        help="corrida de filtro: se guarda en <experimento>/filtro/, que no se versiona")
    parser.add_argument("--out-dir", default=None, help="carpeta base de resultados (por defecto, results/)")
    inicial_grupo = parser.add_mutually_exclusive_group()
    inicial_grupo.add_argument("--guardar-inicial", default=None, metavar="ARCHIVO",
                               help="guarda el baseline construido en ARCHIVO (p. ej. soluciones/global-dia_baseline.pkl)")
    inicial_grupo.add_argument("--inicial-desde", default=None, metavar="ARCHIVO",
                               help="carga el baseline de ARCHIVO en vez de construirlo (debe ser de la misma instancia)")
    parser.add_argument("--guardar-solucion", default=None, metavar="ARCHIVO",
                        help="dónde guardar la mejor solución completa (por defecto, "
                             "soluciones/<instancia>_<experimento>_<variante>_s<semilla>.pkl)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    instancia = cfg["case"]["name"]
    t0 = time.perf_counter()
    inst = build_instance(cfg)
    print(f"Instancia: {len(inst.trips)} viajes, construida en {time.perf_counter() - t0:.1f} s")

    t0 = time.perf_counter()
    if args.inicial_desde:
        meta = leer_meta(args.inicial_desde)
        if meta.get("instancia") not in (None, instancia):
            parser.error(f"{args.inicial_desde} es de la instancia {meta['instancia']}, no de {instancia}")
        inicial = cargar_solucion(args.inicial_desde, inst)
        print(f"Baseline cargado de {args.inicial_desde} (guardado el {meta['fecha']}, commit {meta['commit']}) "
              f"y comprobado en {time.perf_counter() - t0:.1f} s")
    else:
        inicial = build_baseline_solution(inst)
        print(f"Baseline construido en {time.perf_counter() - t0:.1f} s")
        if args.guardar_inicial:
            ruta = guardar_solucion(inicial, inst, args.guardar_inicial,
                                    meta={"instancia": instancia, "config": args.config, "solucion": "baseline"})
            print(f"Baseline guardado en {ruta}")
    semilla = args.semilla if args.semilla is not None else cfg["alns"]["seed"]
    experimento = f"{args.experimento}/filtro" if args.filtro else args.experimento
    nombre = f"{args.variante or variante_por_defecto(args.config, instancia)}_s{semilla}"
    ruta_pkl = Path(args.guardar_solucion or Path("soluciones") / f"{instancia}_{experimento.replace('/', '-')}_{nombre}.pkl")
    meta_pkl = {"instancia": instancia, "config": args.config, "solucion": "alns", "experimento": experimento,
                "corrida": nombre}
    ruta_parcial = ruta_pkl.with_name(ruta_pkl.stem + "_parcial.pkl")

    def guardar_parcial(sol, iteracion):
        guardar_solucion(sol, inst, ruta_parcial, meta={**meta_pkl, "parcial": True, "iteracion": iteracion})
        print(f"[ALNS] mejor solución hasta la iteración {iteracion} guardada en {ruta_parcial}", flush=True)

    resultado = run_alns(inicial, inst, cfg["alns"], args.iteraciones, args.semilla, guardar_parcial=guardar_parcial)
    mejor = resultado.mejor
    costo = evaluate(mejor, inst)
    moneda = cfg.get("costs", {}).get("currency", "?")

    print(f"Iteraciones: {len(resultado.historia)} en {resultado.tiempo_s:.1f} s")
    print(f"Costo: {resultado.costo_inicial:.1f} (baseline) -> {costo.total:.1f} {moneda} "
          f"({100 * (costo.total / resultado.costo_inicial - 1):+.2f} %)")
    print(f"  costo fijo buses: {costo.bus_fixed_cost:.1f}  deadhead: {costo.deadhead:.1f}  "
          f"carga diurna: {costo.daytime_charging:.1f}  carga nocturna: {costo.overnight_charging:.1f}")
    print(f"Buses: {inicial.n_buses} (baseline) -> {mejor.n_buses}")
    print(f"Violaciones de factibilidad: {len(check_solution(mejor, inst))}")

    corrida = {
        "iteraciones": len(resultado.historia),
        "semilla": semilla,
        "solucion_inicial": "baseline",
        "costo_inicial": round(resultado.costo_inicial, 2),
        "destroy_max": cfg["alns"]["destroy_max"],
        "accept_probability": cfg["alns"]["accept_probability"],
    }
    ruta_json, ruta_csv = guardar_corrida("alns", instancia, mejor, inst, resultado.tiempo_s, out_dir=args.out_dir,
                                          cfg=cfg, config_path=args.config, corrida=corrida, experimento=experimento,
                                          nombre=nombre)
    ruta_historia = guardar_historia(nombre, instancia, resultado.historia, args.out_dir, experimento)
    print(f"Resultados guardados en {ruta_json}, {ruta_csv} (y sus cargas) y {ruta_historia}")
    ruta_pkl = guardar_solucion(mejor, inst, ruta_pkl, meta=meta_pkl)
    print(f"Mejor solución completa guardada en {ruta_pkl}")
    ruta_parcial.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
