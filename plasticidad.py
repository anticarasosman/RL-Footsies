"""¿Hay pérdida de plasticidad? Mide las redes guardadas a lo largo del entrenamiento.

Usa las "fotos" que guarda el modo liga (agentes_entrenados/<tipo>_sN_liga/it_XXXX.pt)
más el modelo final, para PPO liga y Dreamer liga. Para cada foto calcula:

  - dormidas_%     : % de neuronas "dormidas" (ReDo, Sokar et al. 2023): la activación
                     media |h_i| de la neurona, dividida por el promedio de su capa, es
                     ≤ τ (por defecto 0.1). Una neurona dormida casi no aporta.
  - saturadas_%    : solo capas tanh (PPO): % de neuronas con |h| > 0.99 en más del 99%
                     de las observaciones. Una neurona saturada tiene gradiente ~0.
  - rango_efectivo : srank (Kumar et al. 2021) de la última capa oculta del actor: cuántas
                     direcciones hacen falta para explicar el 99% de la representación.
                     Se reporta como % del ancho de la capa.
  - norma_pesos    : norma L2 de todos los pesos de la red.
  - perdida_ajuste : prueba de plasticidad. Se copia el cuerpo de la red (sin la última
                     capa), se le pone una cabeza nueva y se entrena unos cientos de pasos
                     para imitar una función al azar fija (la misma para todas las fotos).
                     Si una foto avanzada ajusta peor (pérdida mayor) que la red inicial
                     (it_0000), la red perdió capacidad de aprender cosas nuevas
                     (Lyle et al. 2022).

Las observaciones salen de partidas reales: PPO liga vs Dreamer liga (finales) y
aleatorio vs aleatorio, para que haya situaciones variadas.

Uso:
    python plasticidad.py                    # semillas 1 2 3, una foto cada 50 iteraciones
    python plasticidad.py --semillas 1 --cada 20
Genera resultados/plasticidad.csv y graficos/plasticidad.png
"""
import argparse
import copy
import csv
import glob
import os
import re
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from comun.entorno import crear_entorno  # noqa: E402
from comun.estado import Estado  # noqa: E402
from comun.jugadores import JugadorAleatorio, cargar_jugador  # noqa: E402
from comun.modelos import cargar_modelo  # noqa: E402

CARPETA = "agentes_entrenados"
PASOS_POR_ITERACION = {"ppo": 128 * 64, "dreamer": 16 * 64}
COLORES = {"ppo": "#257de0", "dreamer": "#f47230"}
NOMBRES = {"ppo": "PPO liga", "dreamer": "Dreamer liga"}
METRICAS = [  # (columna, título del panel)
    ("dormidas_actor_%", "% neuronas dormidas (actor)"),
    ("rango_efectivo_%", "rango efectivo del actor (% del ancho)"),
    ("perdida_ajuste", "pérdida de ajuste (más alta = menos plástica)"),
    ("norma_pesos", "norma L2 de los pesos"),
]


def leer_argumentos():
    p = argparse.ArgumentParser(description="Métricas de plasticidad sobre las fotos de la liga.")
    p.add_argument("--semillas", type=int, nargs="*", default=[1, 2, 3])
    p.add_argument("--cada", type=int, default=50, help="usar una foto cada N iteraciones")
    p.add_argument("--pasos-datos", type=int, default=200,
                   help="pasos por partida al juntar observaciones")
    p.add_argument("--tau", type=float, default=0.1, help="umbral de neurona dormida")
    p.add_argument("--pasos-ajuste", type=int, default=400,
                   help="pasos de gradiente de la prueba de plasticidad")
    p.add_argument("--salida-csv", default="resultados/plasticidad.csv")
    p.add_argument("--salida-png", default="graficos/plasticidad.png")
    return p.parse_args()


# ── Datos: observaciones de partidas reales ───────────────────────────


def juntar_observaciones(env, jugador_a, jugador_b, pasos):
    """Secuencias (pasos, partidas, n_obs) desde el punto de vista de ambos jugadores."""
    estado = Estado(env)
    observaciones, nuevas = [], []
    for jugador in (jugador_a, jugador_b):
        if hasattr(jugador, "reiniciar"):
            jugador.reiniciar()
    for _ in range(pasos):
        observaciones.append(torch.cat([estado.next_obs, estado.next_obs_rival]))
        nuevas.append(torch.cat([estado.next_done, estado.next_done]))
        a = jugador_a.actuar(estado.next_obs, estado.next_done)
        b = jugador_b.actuar(estado.next_obs_rival, estado.next_done)
        estado.paso(a, b)
    return torch.stack(observaciones), torch.stack(nuevas)


def datos_de_la_semilla(env, semilla, pasos):
    n_acciones = env.action_space("p1").n
    ppo = cargar_jugador(os.path.join(CARPETA, f"ppo_liga_s{semilla}.pt"), n_acciones)
    dreamer = cargar_jugador(os.path.join(CARPETA, f"dreamer_liga_s{semilla}.pt"), n_acciones)
    aleatorio = JugadorAleatorio(n_acciones)
    obs1, nuevas1 = juntar_observaciones(env, ppo, dreamer, pasos)
    obs2, nuevas2 = juntar_observaciones(env, aleatorio, aleatorio, pasos)
    return torch.cat([obs1, obs2], 1), torch.cat([nuevas1, nuevas2], 1)


# ── Métricas ──────────────────────────────────────────────────────────


def activaciones(red_secuencial, x):
    """Salidas de cada capa de activación (Tanh / SiLU) de un nn.Sequential."""
    salidas = []
    with torch.no_grad():
        for capa in red_secuencial:
            x = capa(x)
            if isinstance(capa, (nn.Tanh, nn.SiLU)):
                salidas.append((type(capa).__name__, x))
    return salidas


def porcentaje_dormidas(salidas, tau):
    dormidas = total = 0
    for _, h in salidas:
        media = h.abs().mean(0)
        puntaje = media / (media.mean() + 1e-9)
        dormidas += (puntaje <= tau).sum().item()
        total += h.shape[1]
    return 100 * dormidas / max(total, 1)


def porcentaje_saturadas(salidas):
    saturadas = total = 0
    for tipo, h in salidas:
        if tipo != "Tanh":
            continue
        saturadas += ((h.abs() > 0.99).float().mean(0) > 0.99).sum().item()
        total += h.shape[1]
    return 100 * saturadas / total if total else float("nan")


def rango_efectivo(h, delta=0.01):
    """srank_δ: cuántos valores singulares explican el (1-δ) de la suma."""
    s = torch.linalg.svdvals(h)
    acumulado = torch.cumsum(s, 0) / s.sum()
    return int((acumulado < 1 - delta).sum().item()) + 1


def norma_pesos(red):
    return torch.sqrt(sum((p.detach() ** 2).sum() for p in red.parameters())).item()


def perdida_de_ajuste(cuerpo, entradas, objetivos, pasos, semilla=0):
    """Entrena cuerpo (copia) + cabeza nueva para imitar `objetivos`; pérdida final."""
    torch.manual_seed(semilla)
    cuerpo = copy.deepcopy(cuerpo)
    with torch.no_grad():
        ancho = cuerpo(entradas[:2]).shape[1]
    modelo = nn.Sequential(cuerpo, nn.Linear(ancho, objetivos.shape[1]))
    optimizador = torch.optim.Adam(modelo.parameters(), lr=1e-3)
    perdidas = []
    for paso in range(pasos):
        idx = torch.randint(0, len(entradas), (512,))
        perdida = F.mse_loss(modelo(entradas[idx]), objetivos[idx])
        optimizador.zero_grad()
        perdida.backward()
        optimizador.step()
        if paso >= pasos - 50:
            perdidas.append(perdida.item())
    return float(np.mean(perdidas))


def funcion_al_azar(n_entrada, n_salida=16, semilla=1234):
    """Una red fija al azar: genera los objetivos de la prueba de plasticidad."""
    generador = torch.Generator().manual_seed(semilla)
    capas = []
    for d_in, d_out in [(n_entrada, 128), (128, n_salida)]:
        lineal = nn.Linear(d_in, d_out)
        with torch.no_grad():
            lineal.weight.copy_(torch.randn(d_out, d_in, generator=generador) / np.sqrt(d_in))
            lineal.bias.zero_()
        capas += [lineal, nn.Tanh()]
    return nn.Sequential(*capas[:-1]).requires_grad_(False)


def objetivos_normalizados(funcion, entradas):
    with torch.no_grad():
        y = funcion(entradas)
    return (y - y.mean(0)) / (y.std(0) + 1e-6)


# ── Por algoritmo ─────────────────────────────────────────────────────


def metricas_ppo(red, obs, objetivos, args):
    entrada = obs.reshape(-1, obs.shape[-1])
    act_actor = activaciones(red.actor, entrada)
    act_critico = activaciones(red.critico, entrada)
    ultima = act_actor[-1][1]
    return {
        "dormidas_actor_%": porcentaje_dormidas(act_actor, args.tau),
        "dormidas_critico_%": porcentaje_dormidas(act_critico, args.tau),
        "saturadas_%": porcentaje_saturadas(act_actor + act_critico),
        "rango_efectivo_%": 100 * rango_efectivo(ultima) / ultima.shape[1],
        "norma_pesos": norma_pesos(red),
        "perdida_ajuste": perdida_de_ajuste(red.actor[:-1], entrada, objetivos,
                                            args.pasos_ajuste),
    }


def features_dreamer(red, obs, nuevas):
    """Recorre las secuencias con el modelo del mundo de esta foto → feat = [h, z]."""
    pasos, n, _ = obs.shape
    feats = []
    with torch.no_grad():
        h, z = red.estado_inicial(n, "cpu")
        accion = torch.zeros(n, red.n_acciones)
        for t in range(pasos):
            if t > 0:
                h, _ = red.paso_imaginado(h, z, accion)
                h = torch.where(nuevas[t].bool().view(-1, 1), torch.zeros_like(h), h)
            z = red.muestrear(red.paso_observado(h, red.codificar(obs[t])))
            feat = torch.cat([h, z], -1)
            accion = F.one_hot(red.dist_actor(feat).probs.argmax(-1), red.n_acciones).float()
            feats.append(feat)
    return torch.cat(feats)


class CuerpoEncoder(nn.Module):
    """El encoder de Dreamer sin su última capa, con el symlog de la entrada."""

    def __init__(self, encoder):
        super().__init__()
        self.capas = encoder[:-1]

    def forward(self, x):
        return self.capas(torch.sign(x) * torch.log1p(x.abs()))


def metricas_dreamer(red, obs, nuevas, objetivos, args):
    entrada = obs.reshape(-1, obs.shape[-1])
    feats = features_dreamer(red, obs, nuevas)
    act_actor = activaciones(red.actor, feats)
    act_critico = activaciones(red.critico, feats)
    act_encoder = activaciones(red.encoder, torch.sign(entrada) * torch.log1p(entrada.abs()))
    ultima = act_actor[-1][1]
    return {
        "dormidas_actor_%": porcentaje_dormidas(act_actor, args.tau),
        "dormidas_critico_%": porcentaje_dormidas(act_critico, args.tau),
        "dormidas_encoder_%": porcentaje_dormidas(act_encoder, args.tau),
        "saturadas_%": float("nan"),
        "rango_efectivo_%": 100 * rango_efectivo(ultima) / ultima.shape[1],
        "norma_pesos": norma_pesos(red),
        "perdida_ajuste": perdida_de_ajuste(CuerpoEncoder(red.encoder), entrada, objetivos,
                                            args.pasos_ajuste),
    }


# ── Fotos ─────────────────────────────────────────────────────────────


def fotos_de(algoritmo, semilla, cada):
    """[(iteración, ruta)] de las fotos elegidas + el modelo final."""
    carpeta = os.path.join(CARPETA, f"{algoritmo}_liga_s{semilla}_liga")
    fotos = []
    for ruta in glob.glob(os.path.join(carpeta, "it_*.pt")):
        iteracion = int(re.search(r"it_(\d+)", ruta).group(1))
        if iteracion % cada == 0:
            fotos.append((iteracion, ruta))
    final = os.path.join(CARPETA, f"{algoritmo}_liga_s{semilla}.pt")
    if os.path.exists(final):
        _, metadatos = cargar_modelo(final)
        fotos.append((metadatos.get("iteraciones") or 0, final))
    return sorted(set(fotos))


def medir(args):
    filas = []
    env = crear_entorno()
    try:
        for semilla in args.semillas:
            faltan = [a for a in ("ppo", "dreamer")
                      if not os.path.exists(os.path.join(CARPETA, f"{a}_liga_s{semilla}.pt"))]
            if faltan:
                print(f"Semilla {semilla}: faltan los modelos de liga de {faltan}; la salto.")
                continue
            print(f"\nSemilla {semilla}: juntando observaciones...")
            obs, nuevas = datos_de_la_semilla(env, semilla, args.pasos_datos)
            entrada = obs.reshape(-1, obs.shape[-1])
            objetivos = objetivos_normalizados(funcion_al_azar(obs.shape[-1]), entrada)
            print(f"   {entrada.shape[0]:,} observaciones")

            for algoritmo in ("ppo", "dreamer"):
                fotos = fotos_de(algoritmo, semilla, args.cada)
                if not fotos:
                    print(f"   {algoritmo}: no encontré fotos en {CARPETA}/{algoritmo}_liga_s{semilla}_liga/")
                    continue
                for iteracion, ruta in fotos:
                    inicio = time.time()
                    red, _ = cargar_modelo(ruta)
                    if algoritmo == "ppo":
                        m = metricas_ppo(red, obs, objetivos, args)
                    else:
                        m = metricas_dreamer(red, obs, nuevas, objetivos, args)
                    fila = {"algoritmo": algoritmo, "semilla": semilla, "iteracion": iteracion,
                            "pasos_M": iteracion * PASOS_POR_ITERACION[algoritmo] / 1e6, **m}
                    filas.append(fila)
                    print(f"   {algoritmo:8s} it {iteracion:4d} | dormidas actor "
                          f"{m['dormidas_actor_%']:5.1f}% | saturadas {m['saturadas_%']:5.1f}% | "
                          f"rango {m['rango_efectivo_%']:5.1f}% | "
                          f"ajuste {m['perdida_ajuste']:.4f} | norma {m['norma_pesos']:7.1f} "
                          f"({time.time() - inicio:.1f} s)")
    finally:
        env.close()
    return filas


# ── Guardar y graficar ────────────────────────────────────────────────


def guardar_csv(filas, ruta):
    os.makedirs(os.path.dirname(ruta) or ".", exist_ok=True)
    columnas = sorted({c for f in filas for c in f},
                      key=lambda c: (c not in ("algoritmo", "semilla", "iteracion", "pasos_M"), c))
    with open(ruta, "w", newline="") as f:
        escritor = csv.DictWriter(f, fieldnames=columnas)
        escritor.writeheader()
        escritor.writerows(filas)
    print(f"\nDatos guardados en {ruta}")


def graficar(filas, ruta):
    os.makedirs(os.path.dirname(ruta) or ".", exist_ok=True)
    fig, paneles = plt.subplots(2, 2, figsize=(11, 7))
    for panel, (columna, titulo) in zip(paneles.flat, METRICAS):
        for algoritmo in ("ppo", "dreamer"):
            propias = [f for f in filas if f["algoritmo"] == algoritmo]
            iteraciones = sorted({f["iteracion"] for f in propias})
            if not iteraciones:
                continue
            medias, desv, pasos = [], [], []
            for it in iteraciones:
                valores = [f[columna] for f in propias if f["iteracion"] == it]
                medias.append(np.mean(valores))
                desv.append(np.std(valores, ddof=1) if len(valores) > 1 else 0)
                pasos.append(it * PASOS_POR_ITERACION[algoritmo] / 1e6)
            medias, desv = np.array(medias), np.array(desv)
            n = len({f["semilla"] for f in propias})
            panel.plot(pasos, medias, color=COLORES[algoritmo], linewidth=2,
                       marker="o", markersize=4, label=f"{NOMBRES[algoritmo]} (n={n})")
            panel.fill_between(pasos, medias - desv, medias + desv,
                               color=COLORES[algoritmo], alpha=0.15, linewidth=0)
        panel.set_title(titulo, fontsize=10, loc="left")
        panel.set_xlabel("pasos de juego (millones)")
        panel.grid(axis="y", color="#e5e5e5", linewidth=0.8)
        for borde in ("top", "right"):
            panel.spines[borde].set_visible(False)
    paneles[0, 0].legend(frameon=False, fontsize=9)
    fig.suptitle("Métricas de plasticidad a lo largo del entrenamiento (media ± 1 desv. "
                 "estándar entre semillas)", fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(ruta, dpi=160)
    plt.close(fig)
    print(f"Gráfico guardado en {ruta}")


def main():
    args = leer_argumentos()
    torch.manual_seed(0)
    np.random.seed(0)
    torch.set_num_threads(min(4, max(1, (os.cpu_count() or 2) // 2 - 1)))
    filas = medir(args)
    if not filas:
        print("No se midió nada.")
        return
    guardar_csv(filas, args.salida_csv)
    graficar(filas, args.salida_png)


if __name__ == "__main__":
    main()
