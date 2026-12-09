"""Torneo todos contra todos entre modelos entrenados, y resumen de varios torneos.

1) Jugar un torneo con los 8 modelos de una semilla (más el aleatorio como referencia):
       python torneo.py --semilla 1
   Guarda cada enfrentamiento en resultados/torneo_s1.csv y muestra:
     - la matriz de enfrentamientos (% de victorias de la fila contra la columna)
     - un ranking con un rating tipo Elo (Bradley-Terry) y el promedio de victorias

   También se pueden dar los modelos a mano:
       python torneo.py --modelos agentes_entrenados/a.pt agentes_entrenados/b.pt aleatorio --salida resultados/mi_torneo.csv

2) Combinar los torneos de varias semillas (promedio ± desviación estándar):
       python torneo.py --combinar resultados/torneo_s1.csv resultados/torneo_s2.csv resultados/torneo_s3.csv

Los modelos de distintas semillas se agrupan por su "tipo": el nombre sin el _sN
(ppo_liga_s1, ppo_liga_s2 y ppo_liga_s3 son todos "ppo_liga").
"""
import argparse
import csv
import itertools
import os
import re
import time
import traceback

import numpy as np
import torch

from comun.entorno import NUM_ENVS, crear_entorno
from comun.evaluacion import evaluar
from comun.jugadores import cargar_jugador

CARPETA_MODELOS = "agentes_entrenados"
TIPOS = ["ppo_vs_aleatorio", "ppo_selfplay", "ppo_liga", "ppo_vs_dreamer",
         "dreamer_vs_aleatorio", "dreamer_selfplay", "dreamer_liga", "dreamer_vs_ppo"]
COLUMNAS = ["jugador_a", "jugador_b", "victorias_a", "victorias_b", "empates",
            "victorias_a_como_p1", "derrotas_a_como_p1",
            "victorias_a_como_p2", "derrotas_a_como_p2"]


def leer_argumentos():
    p = argparse.ArgumentParser(description="Torneo todos contra todos.")
    p.add_argument("--semilla", type=int, default=None,
                   help="usar los 8 modelos estándar de esta semilla (tipo_sN.pt)")
    p.add_argument("--modelos", nargs="*", default=None,
                   help="rutas a .pt y/o 'aleatorio' (en vez de --semilla)")
    p.add_argument("--sin-aleatorio", action="store_true",
                   help="no incluir al aleatorio como referencia")
    p.add_argument("--pasos", type=int, default=2048, help="pasos por enfrentamiento")
    p.add_argument("--num-envs", type=int, default=NUM_ENVS)
    p.add_argument("--salida", default=None, help="CSV de resultados")
    p.add_argument("--combinar", nargs="*", default=None,
                   help="CSVs de torneos ya jugados para promediarlos (no juega nada)")
    return p.parse_args()


def tipo_de(nombre):
    """ppo_liga_s2 → ppo_liga."""
    return re.sub(r"_s\d+$", "", nombre)


# ── Ratings ───────────────────────────────────────────────────────────


def ratings_bradley_terry(nombres, victorias, iteraciones=1000):
    """Rating tipo Elo a partir de victorias[i][j] (victorias de i contra j).

    Bradley-Terry: P(i le gana a j) = f_i / (f_i + f_j). Se ajusta f con el algoritmo
    MM y se pasa a escala Elo (400·log10). El aleatorio queda en 0 si está; si no,
    el promedio queda en 0. Un rating 200 puntos mayor ≈ 76% de victorias esperadas.
    """
    n = len(nombres)
    w = np.array(victorias, dtype=float) + 0.5 * (1 - np.eye(n))  # evita divisiones por 0
    partidas = w + w.T
    fuerza = np.ones(n)
    for _ in range(iteraciones):
        denominador = (partidas / (fuerza[:, None] + fuerza[None, :])).sum(1)
        fuerza = w.sum(1) / denominador
        fuerza /= np.exp(np.log(fuerza).mean())
    elo = 400 * np.log10(fuerza)
    referencia = elo[nombres.index("aleatorio")] if "aleatorio" in nombres else elo.mean()
    return dict(zip(nombres, elo - referencia))


def tablas_desde_filas(filas):
    """Filas del CSV → (nombres, matriz de victorias, matriz de % de victorias)."""
    nombres = []
    for fila in filas:
        for clave in ("jugador_a", "jugador_b"):
            if fila[clave] not in nombres:
                nombres.append(fila[clave])
    indice = {nombre: i for i, nombre in enumerate(nombres)}
    victorias = np.zeros((len(nombres), len(nombres)))
    for fila in filas:
        a, b = indice[fila["jugador_a"]], indice[fila["jugador_b"]]
        victorias[a, b] += int(fila["victorias_a"])
        victorias[b, a] += int(fila["victorias_b"])
    total = victorias + victorias.T
    porcentaje = np.divide(victorias, total, out=np.full_like(victorias, np.nan), where=total > 0)
    return nombres, victorias, porcentaje


# ── Mostrar resultados ────────────────────────────────────────────────


def ordenar_por_rating(nombres, elo):
    return sorted(nombres, key=lambda nombre: -elo[nombre])


def imprimir_matriz(orden, celda):
    """celda(fila, columna) → texto de 7 caracteres."""
    ancho = max(len(n) for n in orden)
    print("\n% de victorias de la fila contra la columna (columnas numeradas como las filas)")
    print(f"{'':{ancho + 4}s}  " + "  ".join(f"{i + 1:>7d}" for i in range(len(orden))))
    for i, fila in enumerate(orden):
        celdas = "  ".join(celda(fila, columna) for columna in orden)
        print(f"{i + 1:2d}. {fila:{ancho}s}  {celdas}")


def imprimir_ranking(orden, texto_elo, texto_promedio):
    ancho = max(len(n) for n in orden)
    print(f"\n{'Ranking':{ancho + 4}s}  {'rating':>14s}  {'promedio vs agentes':>20s}")
    for i, nombre in enumerate(orden):
        print(f"{i + 1:2d}. {nombre:{ancho}s}  {texto_elo(nombre):>14s}  "
              f"{texto_promedio(nombre):>20s}")
    print("\nrating: tipo Elo (aleatorio = 0). promedio vs agentes: % de victorias "
          "promedio contra los demás modelos (sin contar al aleatorio).")


def promedio_vs_agentes(nombres, porcentaje):
    agentes = [i for i, n in enumerate(nombres) if n != "aleatorio"]
    return {nombres[i]: np.nanmean([porcentaje[i, j] for j in agentes if j != i])
            for i in agentes}


def mostrar_torneo(filas):
    nombres, victorias, porcentaje = tablas_desde_filas(filas)
    nombres_tipo = [tipo_de(n) for n in nombres]
    elo = ratings_bradley_terry(nombres_tipo, victorias)
    promedio = promedio_vs_agentes(nombres_tipo, porcentaje)
    indice = {n: i for i, n in enumerate(nombres_tipo)}
    orden = ordenar_por_rating(nombres_tipo, elo)

    def celda(fila, columna):
        if fila == columna:
            return f"{'—':>7s}"
        return f"{100 * porcentaje[indice[fila], indice[columna]]:6.1f}%"

    imprimir_matriz(orden, celda)
    imprimir_ranking(orden, lambda n: f"{elo[n]:+.0f}",
                     lambda n: f"{100 * promedio[n]:.1f}%" if n in promedio else "—")


# ── Jugar un torneo ───────────────────────────────────────────────────


def modelos_de_la_semilla(semilla, incluir_aleatorio):
    especificaciones = []
    for tipo in TIPOS:
        ruta = os.path.join(CARPETA_MODELOS, f"{tipo}_s{semilla}.pt")
        if os.path.exists(ruta):
            especificaciones.append(ruta)
        else:
            print(f"Aviso: falta {ruta}; no participa.")
    if incluir_aleatorio:
        especificaciones.append("aleatorio")
    return especificaciones


def jugar_torneo(especificaciones, args):
    torch.manual_seed(0)
    np.random.seed(0)
    env = crear_entorno(args.num_envs)
    filas = []
    try:
        n_acciones = env.action_space("p1").n
        jugadores = [cargar_jugador(e, n_acciones) for e in especificaciones]
        pares = list(itertools.combinations(jugadores, 2))
        print(f"\n{len(jugadores)} jugadores, {len(pares)} enfrentamientos de "
              f"{args.pasos} pasos.\n")
        inicio = time.time()
        for k, (a, b) in enumerate(pares, 1):
            r = evaluar(a, b, env, args.pasos)
            filas.append({
                "jugador_a": a.nombre, "jugador_b": b.nombre,
                "victorias_a": r["total"]["victorias"], "victorias_b": r["total"]["derrotas"],
                "empates": r["total"]["empates"],
                "victorias_a_como_p1": r["p1"]["victorias"],
                "derrotas_a_como_p1": r["p1"]["derrotas"],
                "victorias_a_como_p2": r["p2"]["victorias"],
                "derrotas_a_como_p2": r["p2"]["derrotas"],
            })
            minutos = (time.time() - inicio) / 60
            print(f"[{k:2d}/{len(pares)}] {a.nombre:26s} vs {b.nombre:26s} "
                  f"{r['total']['win_rate']:6.1%}  ({minutos:.1f} min)")
    finally:
        env.close()
    return filas


def guardar_csv(filas, ruta):
    carpeta = os.path.dirname(ruta)
    if carpeta:
        os.makedirs(carpeta, exist_ok=True)
    with open(ruta, "w", newline="") as f:
        escritor = csv.DictWriter(f, fieldnames=COLUMNAS)
        escritor.writeheader()
        escritor.writerows(filas)
    print(f"\nResultados guardados en {ruta}")


def leer_csv(ruta):
    with open(ruta, newline="") as f:
        return list(csv.DictReader(f))


# ── Combinar varios torneos ───────────────────────────────────────────


def combinar(rutas):
    """Promedio ± desviación estándar entre torneos (normalmente, uno por semilla)."""
    ratings, porcentajes, promedios = [], [], []
    for ruta in rutas:
        nombres, victorias, porcentaje = tablas_desde_filas(leer_csv(ruta))
        tipos = [tipo_de(n) for n in nombres]
        ratings.append(ratings_bradley_terry(tipos, victorias))
        porcentajes.append({(tipos[i], tipos[j]): porcentaje[i, j]
                            for i in range(len(tipos)) for j in range(len(tipos)) if i != j})
        promedios.append(promedio_vs_agentes(tipos, porcentaje))

    tipos = sorted(set().union(*ratings))
    elo_medio = {t: np.mean([r[t] for r in ratings if t in r]) for t in tipos}
    orden = ordenar_por_rating(tipos, elo_medio)

    def media_y_desv(valores):
        valores = [v for v in valores if v is not None and not np.isnan(v)]
        if not valores:
            return None, None, 0
        return np.mean(valores), (np.std(valores, ddof=1) if len(valores) > 1 else 0.0), len(valores)

    def celda(fila, columna):
        if fila == columna:
            return f"{'—':>7s}"
        media, _, n = media_y_desv([p.get((fila, columna)) for p in porcentajes])
        return f"{'?':>7s}" if n == 0 else f"{100 * media:6.1f}%"

    def texto_elo(t):
        media, desv, n = media_y_desv([r.get(t) for r in ratings])
        return f"{media:+.0f} ± {desv:.0f} (n={n})"

    def texto_promedio(t):
        media, desv, n = media_y_desv([p.get(t) for p in promedios])
        return "—" if n == 0 else f"{100 * media:.1f}% ± {100 * desv:.1f}"

    print(f"\nCombinando {len(rutas)} torneos: {', '.join(rutas)}")
    print("Matriz: promedio entre torneos. Ranking: promedio ± desviación estándar.")
    imprimir_matriz(orden, celda)
    imprimir_ranking(orden, texto_elo, texto_promedio)


# ── Programa principal ────────────────────────────────────────────────


def main():
    args = leer_argumentos()
    if args.combinar:
        combinar(args.combinar)
        return

    if args.modelos:
        especificaciones = list(args.modelos)
        if not args.sin_aleatorio and "aleatorio" not in especificaciones:
            especificaciones.append("aleatorio")
        salida = args.salida or "resultados/torneo.csv"
    elif args.semilla is not None:
        especificaciones = modelos_de_la_semilla(args.semilla, not args.sin_aleatorio)
        salida = args.salida or f"resultados/torneo_s{args.semilla}.csv"
    else:
        print("Indica --semilla N, --modelos ... o --combinar ...  (ver --help)")
        return

    if len(especificaciones) < 2:
        print("Hacen falta al menos 2 jugadores.")
        return
    try:
        filas = jugar_torneo(especificaciones, args)
        guardar_csv(filas, salida)
        mostrar_torneo(filas)
    except KeyboardInterrupt:
        print("\nTorneo interrumpido.")
    except Exception:
        print("Falló con este error:")
        traceback.print_exc()


if __name__ == "__main__":
    main()
