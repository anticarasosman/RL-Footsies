"""Curvas de aprendizaje a partir de los logs de entrenamiento.

Lee todos los logs (salida de entrenar.py y coentrenar.py), extrae las evaluaciones
periódicas contra los rivales fijos ([eval it N] vs RIVAL | ... total X% ...) y dibuja,
para cada rival, el % de victorias versus los pasos de juego: promedio entre semillas
± una desviación estándar.

Uso:
    python graficar.py                       # lee logs/*.log, guarda en graficos/
    python graficar.py --logs logs otra_carpeta --salida graficos
    python graficar.py --suavizar 3          # promedio móvil de 3 evaluaciones

Genera, por cada rival de evaluación:
    graficos/curvas_vs_<rival>.png   (un panel por algoritmo, una línea por forma de entrenar)
y una tabla con todos los puntos:  graficos/curvas.csv

Nota: el retorno de un episodio es +1 (gana), −1 (pierde) o 0 (empate), así que con
pocos empates el retorno esperado es ≈ 2·(% de victorias) − 1.
"""
import argparse
import csv
import glob
import os
import re
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Pasos de juego por iteración (64 partidas en paralelo)
PASOS_POR_ITERACION = {"ppo": 128 * 64, "dreamer": 16 * 64}

# Cómo se llama y de qué color va cada forma de entrenar (paleta validada, orden fijo)
REGIMENES = [  # (sufijo del tipo, etiqueta, color)
    ("vs_aleatorio", "vs aleatorio", "#257de0"),
    ("selfplay", "self-play", "#f47230"),
    ("liga", "liga", "#00b894"),
    ("vs_otro", "coentrenamiento", "#f2a600"),
]
ALGORITMOS = [("ppo", "PPO"), ("dreamer", "Dreamer")]

RE_ENTRENAR = re.compile(r"Entrenando (\w+) en modo (\w+), semilla (\d+), \d+ iteraciones → (\S+)")
RE_COENTRENAR = re.compile(r"Coentrenando PPO .*semilla (\d+)")
RE_APRENDIZ = re.compile(r"^\s+(PPO|Dreamer):\s*$")
RE_EVAL = re.compile(r"\[eval it\s+(\d+)\] vs (\S+)\s+\| como p1\s+[\d.]+% \| como p2\s+[\d.]+% "
                     r"\| total\s+([\d.]+)% \| (\d+) partidas")


def leer_argumentos():
    p = argparse.ArgumentParser(description="Curvas de aprendizaje desde los logs.")
    p.add_argument("--logs", nargs="*", default=["logs"], help="carpetas o archivos de logs")
    p.add_argument("--salida", default="graficos")
    p.add_argument("--suavizar", type=int, default=1,
                   help="promedio móvil sobre N evaluaciones (1 = sin suavizar)")
    return p.parse_args()


def archivos_de_log(rutas):
    archivos = []
    for ruta in rutas:
        if os.path.isdir(ruta):
            archivos += sorted(glob.glob(os.path.join(ruta, "*.log")))
        elif os.path.exists(ruta):
            archivos.append(ruta)
    return archivos


def leer_logs(archivos):
    """→ {nombre_de_corrida: {rival: {iteración: (% victorias, partidas)}}} y el algoritmo de cada corrida."""
    datos = defaultdict(lambda: defaultdict(dict))
    algoritmo_de = {}
    for archivo in archivos:
        actual = None
        coentrenamiento = None  # semilla, si este bloque es un coentrenamiento
        with open(archivo, encoding="utf-8", errors="replace") as f:
            for linea in f:
                m = RE_ENTRENAR.search(linea)
                if m:
                    algoritmo, _, _, nombre = m.groups()
                    actual, coentrenamiento = nombre, None
                    algoritmo_de[nombre] = algoritmo
                    continue
                m = RE_COENTRENAR.search(linea)
                if m:
                    coentrenamiento, actual = m.group(1), None
                    continue
                m = RE_APRENDIZ.match(linea)
                if m and coentrenamiento is not None:
                    if m.group(1) == "PPO":
                        actual = f"ppo_vs_dreamer_s{coentrenamiento}"
                        algoritmo_de[actual] = "ppo"
                    else:
                        actual = f"dreamer_vs_ppo_s{coentrenamiento}"
                        algoritmo_de[actual] = "dreamer"
                    continue
                m = RE_EVAL.search(linea)
                if m and actual is not None:
                    iteracion, rival, total, partidas = m.groups()
                    datos[actual][rival][int(iteracion)] = (float(total) / 100, int(partidas))
    return datos, algoritmo_de


def tipo_y_semilla(nombre):
    m = re.match(r"(.+)_s(\d+)$", nombre)
    return (m.group(1), int(m.group(2))) if m else (nombre, None)


def regimen_de(tipo):
    """ppo_vs_dreamer / dreamer_vs_ppo → vs_otro; los demás, por su sufijo."""
    if tipo in ("ppo_vs_dreamer", "dreamer_vs_ppo"):
        return "vs_otro"
    for sufijo, _, _ in REGIMENES:
        if tipo.endswith(sufijo):
            return sufijo
    return None


def suavizar(valores, n):
    if n <= 1 or len(valores) < n:
        return np.asarray(valores)
    nucleo = np.ones(n) / n
    relleno = np.pad(valores, (n // 2, n - 1 - n // 2), mode="edge")
    return np.convolve(relleno, nucleo, mode="valid")


def curvas_promedio(datos, algoritmo_de, rival, n_suavizar):
    """→ {tipo: (pasos, media, desviación, n_semillas)} para un rival de evaluación."""
    por_tipo = defaultdict(list)  # tipo → [(iteraciones, valores)]
    for nombre, por_rival in datos.items():
        if rival not in por_rival:
            continue
        tipo, _ = tipo_y_semilla(nombre)
        puntos = sorted(por_rival[rival].items())
        iteraciones = np.array([it for it, _ in puntos])
        valores = suavizar(np.array([v for _, (v, _) in puntos]), n_suavizar)
        por_tipo[tipo].append((iteraciones, valores, algoritmo_de[nombre]))

    curvas = {}
    for tipo, corridas in por_tipo.items():
        comunes = sorted(set.intersection(*[set(its.tolist()) for its, _, _ in corridas]))
        if not comunes:
            continue
        matriz = np.array([[dict(zip(its.tolist(), vals))[it] for it in comunes]
                           for its, vals, _ in corridas])
        pasos = np.array(comunes) * PASOS_POR_ITERACION[corridas[0][2]] / 1e6
        desviacion = matriz.std(0, ddof=1) if len(corridas) > 1 else np.zeros(len(comunes))
        curvas[tipo] = (pasos, matriz.mean(0), desviacion, len(corridas))
    return curvas


def dibujar(curvas, rival, ruta):
    fig, paneles = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    pasos_max = max((c[0].max() for c in curvas.values()), default=1)
    for panel, (clave_alg, nombre_alg) in zip(paneles, ALGORITMOS):
        for sufijo, etiqueta, color in REGIMENES:
            tipo = next((t for t in curvas if t.startswith(clave_alg + "_")
                         and regimen_de(t) == sufijo), None)
            if tipo is None:
                continue
            pasos, media, desv, n = curvas[tipo]
            panel.plot(pasos, 100 * media, color=color, linewidth=2,
                       label=f"{etiqueta} (n={n})")
            panel.fill_between(pasos, 100 * (media - desv), 100 * (media + desv),
                               color=color, alpha=0.15, linewidth=0)
        panel.axhline(50, color="#999999", linewidth=1, linestyle=":")
        panel.set_title(nombre_alg, fontsize=12, loc="left")
        panel.set_xlabel("pasos de juego (millones)")
        panel.set_xlim(0, pasos_max)
        panel.set_ylim(0, 100)
        panel.grid(axis="y", color="#e5e5e5", linewidth=0.8)
        for borde in ("top", "right"):
            panel.spines[borde].set_visible(False)
        panel.legend(frameon=False, fontsize=9, loc="lower right")
    paneles[0].set_ylabel(f"% de victorias vs {rival}")
    fig.suptitle(f"Curvas de aprendizaje: evaluación contra {rival} "
                 "(media ± 1 desv. estándar entre semillas)", fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(ruta, dpi=160)
    plt.close(fig)
    print(f"Gráfico guardado en {ruta}")


def guardar_csv(datos, ruta):
    with open(ruta, "w", newline="") as f:
        escritor = csv.writer(f)
        escritor.writerow(["corrida", "tipo", "semilla", "rival", "iteracion",
                           "win_rate", "partidas"])
        for nombre, por_rival in sorted(datos.items()):
            tipo, semilla = tipo_y_semilla(nombre)
            for rival, puntos in sorted(por_rival.items()):
                for iteracion, (valor, partidas) in sorted(puntos.items()):
                    escritor.writerow([nombre, tipo, semilla, rival, iteracion,
                                       f"{valor:.4f}", partidas])
    print(f"Datos guardados en {ruta}")


def main():
    args = leer_argumentos()
    archivos = archivos_de_log(args.logs)
    if not archivos:
        print("No encontré logs. Indica la carpeta con --logs.")
        return
    datos, algoritmo_de = leer_logs(archivos)
    print(f"{len(archivos)} archivos, {len(datos)} corridas:")
    for nombre in sorted(datos):
        print(f"   {nombre:28s} rivales: {', '.join(sorted(datos[nombre]))}")

    os.makedirs(args.salida, exist_ok=True)
    guardar_csv(datos, os.path.join(args.salida, "curvas.csv"))
    rivales = sorted({rival for por_rival in datos.values() for rival in por_rival})
    for rival in rivales:
        curvas = curvas_promedio(datos, algoritmo_de, rival, args.suavizar)
        if curvas:
            dibujar(curvas, rival, os.path.join(args.salida, f"curvas_vs_{rival}.png"))


if __name__ == "__main__":
    main()
