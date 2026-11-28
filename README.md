# Capstone: programación de buses eléctricos de Red Movilidad

Código y resultados del informe final (Grupo 26). La solución principal usa la red completa: los 64.502 viajes de un día
hábil y cinco electroterminales. La reducción de flota quita viajes (de 38.297 a 60.199, según el nivel) y La Primavera
agrega un sexto electroterminal.

## Dónde están los resultados

| Resultado del informe | Carpeta |
|---|---|
| Caso base y ALNS, 15.000 iteraciones (Tablas 5.1 y 5.4) | `results/global-dia/` (`baseline.json`, `E2-solo-red/`) |
| ALNS, 25.000 iteraciones (Sección 5.4.2) | `results/global-dia/E3-25k/` |
| Sexto electroterminal en La Primavera, 6T3 (Tabla 6.2) | `results/global-dia-6T3-sinlim/` |
| Reducción de flota al 90, 80, 70 y 60 % (Tabla 6.3) | `results/global-dia-indice2-B6060/`, `-B5386/`, `-B4713/`, `-B4040/` |
| Consumo 1,8 kWh/km, SOC mínimo 20 % y velocidad de *deadhead* 25 km/h (Tabla 6.1) | `results/global-dia-con18/`, `-soc20/`, `-vel25/` |

## Instalación

Requiere Python 3.12 y una licencia de Gurobi activa.

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install numpy pandas scipy networkx pyyaml gurobipy matplotlib geopandas tqdm openpyxl alns==7.0.0
$env:PYTHONPATH = "src"
```

## Solución principal

Primero se construye el caso base y se guarda; el ALNS parte de esa solución.

```powershell
python scripts/run_baseline.py --config config/instances/global-dia.yaml --guardar-solucion soluciones/global-dia_baseline.pkl
```

ALNS con la configuración definitiva (15.000 iteraciones, semilla 1):

```powershell
python scripts/run_alns.py --config config/instances/global-dia.yaml --experimento E2-solo-red --semilla 1 --iteraciones 15000 --inicial-desde soluciones/global-dia_baseline.pkl
```

Misma corrida con 25.000 iteraciones:

```powershell
python scripts/run_alns.py --config config/instances/global-dia.yaml --experimento E3-25k --semilla 1 --iteraciones 25000 --inicial-desde soluciones/global-dia_baseline.pkl
```

## Sensibilidad: sexto electroterminal en La Primavera (6T3)

```powershell
python scripts/run_baseline.py --config config/instances/global-dia-6T3-sinlim.yaml --guardar-solucion soluciones/global-dia-6T3-sinlim_baseline.pkl
python scripts/run_alns.py --config config/instances/global-dia-6T3-sinlim.yaml --experimento E2-solo-red --semilla 1 --iteraciones 15000 --inicial-desde soluciones/global-dia-6T3-sinlim_baseline.pkl
```

## Sensibilidad: reducción de flota (90 % a 60 %)

| Nivel | Flota `B` | Configuración |
|---|---|---|
| 90 % | 6.060 buses | `config/instances/global-dia-indice2-B6060.yaml` |
| 80 % | 5.386 buses | `config/instances/global-dia-indice2-B5386.yaml` |
| 70 % | 4.713 buses | `config/instances/global-dia-indice2-B4713.yaml` |
| 60 % | 4.040 buses | `config/instances/global-dia-indice2-B4040.yaml` |

Cada nivel se corre por separado, con su caso base y su ALNS:

```powershell
python scripts/run_baseline.py --config config/instances/global-dia-indice2-B6060.yaml --guardar-solucion soluciones/global-dia-indice2-B6060_baseline.pkl
python scripts/run_alns.py --config config/instances/global-dia-indice2-B6060.yaml --experimento E1-flota90 --semilla 1 --iteraciones 15000 --inicial-desde soluciones/global-dia-indice2-B6060_baseline.pkl
```

```powershell
python scripts/run_baseline.py --config config/instances/global-dia-indice2-B5386.yaml --guardar-solucion soluciones/global-dia-indice2-B5386_baseline.pkl
python scripts/run_alns.py --config config/instances/global-dia-indice2-B5386.yaml --experimento E1-flota80 --semilla 1 --iteraciones 15000 --inicial-desde soluciones/global-dia-indice2-B5386_baseline.pkl
```

```powershell
python scripts/run_baseline.py --config config/instances/global-dia-indice2-B4713.yaml --guardar-solucion soluciones/global-dia-indice2-B4713_baseline.pkl
python scripts/run_alns.py --config config/instances/global-dia-indice2-B4713.yaml --experimento E1-flota70 --semilla 1 --iteraciones 15000 --inicial-desde soluciones/global-dia-indice2-B4713_baseline.pkl
```

```powershell
python scripts/run_baseline.py --config config/instances/global-dia-indice2-B4040.yaml --guardar-solucion soluciones/global-dia-indice2-B4040_baseline.pkl
python scripts/run_alns.py --config config/instances/global-dia-indice2-B4040.yaml --experimento E1-flota60 --semilla 1 --iteraciones 15000 --inicial-desde soluciones/global-dia-indice2-B4040_baseline.pkl
```

## Sensibilidad: consumo, SOC mínimo y velocidad de *deadhead*

```powershell
foreach ($v in "con18", "soc20", "vel25") {
    python scripts/run_baseline.py --config config/instances/global-dia-$v.yaml --guardar-solucion soluciones/global-dia-${v}_baseline.pkl
    python scripts/run_alns.py --config config/instances/global-dia-$v.yaml --experimento S3 --semilla 1 --iteraciones 15000 --inicial-desde soluciones/global-dia-${v}_baseline.pkl
}
```

## Tiempos de cómputo de referencia

Caso base de la red completa: 1,1 h. ALNS con 15.000 iteraciones: 6,4 h; con 25.000 iteraciones: 10,6 h.
