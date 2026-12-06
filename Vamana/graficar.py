import csv
import os
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

USO = 'Uso: python graficar.py resultados_hnsw.csv resultados_vamana.csv [carpeta_salida]'

OBJETIVOS = (0.90, 0.95, 0.99, 0.995)

def leer(rutas):
    series = defaultdict(list)
    construccion = {}
    ks = set()
    for ruta in rutas:
        with open(ruta, newline="", encoding="utf-8") as f:
            for fila in csv.DictReader(f):
                estructura = fila.get("estructura")
                variante = fila["tag"] if not estructura or estructura in fila["tag"] else f"{estructura}:{fila['tag']}"
                nombre = f"{variante} ({fila['busqueda']})"
                series[nombre].append(
                    (float(fila["recall"]), float(fila["qps"]), float(fila["dist_por_consulta"]))
                )
                ks.add(fila.get("k") or "10")
                construccion[variante] = (float(fila["construccion_s"]), float(fila["construccion_distancias"]))
    for nombre in series:

        puntos = sorted(series[nombre], key=lambda p: p[2])
        corte = []
        for p in puntos:
            corte.append(p)
            if p[0] >= 0.9999:
                break
        series[nombre] = corte
    return series, construccion, "/".join(sorted(ks, key=int))

def costo_para(puntos, objetivo):

    for recall, qps, dist in sorted(puntos, key=lambda p: p[2]):
        if recall >= objetivo:
            return qps, dist
    return None

def main():
    args = sys.argv[1:]
    rutas = [a for a in args if a.lower().endswith(".csv")]
    otros = [a for a in args if not a.lower().endswith(".csv")]
    if not rutas:
        print(USO)
        sys.exit(1)
    salida = otros[0] if otros else "."
    os.makedirs(salida, exist_ok=True)
    series, construccion, k = leer(rutas)

    for eje, indice, archivo in (
        ("Consultas por segundo (1 hilo)", 1, "recall_vs_qps.png"),
        ("Distancias calculadas por consulta", 2, "recall_vs_distancias.png"),
    ):
        fig, ax = plt.subplots(figsize=(8, 5.5))
        for nombre, puntos in sorted(series.items()):
            estilo = "--" if "adaptativa" in nombre else "-"
            ax.plot([p[indice] for p in puntos], [p[0] for p in puntos], estilo, marker="o", ms=3, label=nombre)
        ax.set_xscale("log")
        ax.set_xlabel(eje)
        ax.set_ylabel(f"Recall@{k}")
        minimo = min(p[0] for puntos in series.values() for p in puntos)
        ax.set_ylim(max(0.0, minimo - 0.01), 1.001)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(salida, archivo), dpi=150)
        plt.close(fig)

    nombres = list(construccion)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.5))
    a1.bar(nombres, [construccion[n][0] for n in nombres])
    a1.set_ylabel("Segundos")
    a1.set_title("Tiempo de construcción")
    a2.bar(nombres, [construccion[n][1] / 1e9 for n in nombres])
    a2.set_ylabel("Miles de millones")
    a2.set_title("Distancias calculadas al construir")
    for a in (a1, a2):
        a.tick_params(axis="x", rotation=30)
        a.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(salida, "construccion.png"), dpi=150)

    lineas = [f"Comparación (recall@{k}): costo mínimo medido para llegar a cada recall", ""]
    encabezado = f"{'variante':42s}" + "".join(f"{'recall>=' + str(o):>24s}" for o in OBJETIVOS)
    lineas += [encabezado, f"{'':42s}" + "".join(f"{'QPS / dist por consulta':>24s}" for _ in OBJETIVOS)]
    for nombre, puntos in sorted(series.items()):
        celdas = []
        for o in OBJETIVOS:
            r = costo_para(puntos, o)
            celdas.append(f"{'no llega':>24s}" if r is None else f"{r[0]:>13.0f} / {r[1]:>8.0f}")
        lineas.append(f"{nombre:42s}" + "".join(celdas))
    lineas += ["", f"{'variante':42s}{'construcción (s)':>18s}{'distancias':>14s}"]
    for n in nombres:
        lineas.append(f"{n:42s}{construccion[n][0]:>18.2f}{construccion[n][1]:>14.3g}")
    texto = "\n".join(lineas)
    with open(os.path.join(salida, "comparacion.txt"), "w", encoding="utf-8") as f:
        f.write(texto + "\n")
    print(texto)
    print(f"\nGráficos y tabla guardados en {os.path.abspath(salida)}")

if __name__ == "__main__":
    main()
