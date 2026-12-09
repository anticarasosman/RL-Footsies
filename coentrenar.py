"""Coentrenamiento: PPO y Dreamer aprenden al mismo tiempo, cada uno contra el otro.

En cada ronda:
  1. PPO juega `--ppo-por-ronda` iteraciones contra una copia congelada del Dreamer actual.
  2. Dreamer juega `--dreamer-por-ronda` iteraciones contra una copia congelada del PPO actual.

Con los valores por defecto (1 de PPO y 2 de Dreamer por ronda, 500 rondas) cada uno
hace las mismas iteraciones que en los demás entrenamientos: 500 de PPO y 1000 de Dreamer.

Cada algoritmo juega en su propio entorno, así sus partidas no se mezclan.
Una sola corrida produce dos modelos:
    agentes_entrenados/ppo_vs_dreamer_sN.pt
    agentes_entrenados/dreamer_vs_ppo_sN.pt

Ejemplos:
    python coentrenar.py --semilla 1
    python coentrenar.py --semilla 2 --rondas 500
"""
import argparse
import copy
import os
import time
import traceback

import torch

from algoritmos.dreamer import Dreamer
from algoritmos.ppo import PPO
from comun.entorno import NUM_ENVS, crear_entorno
from comun.estado import Estado
from comun.modelos import guardar_modelo
from comun.registro import Registro
from entrenar import (CARPETA_MODELOS, RIVALES_EVAL, cargar_rivales_eval,
                      evaluar_contra_rivales, fijar_semilla, hilos_por_defecto,
                      imprimir_progreso)


def leer_argumentos():
    p = argparse.ArgumentParser(description="Coentrenar PPO y Dreamer, uno contra el otro.")
    p.add_argument("--semilla", type=int, default=1)
    p.add_argument("--rondas", type=int, default=500)
    p.add_argument("--ppo-por-ronda", type=int, default=1)
    p.add_argument("--dreamer-por-ronda", type=int, default=2)
    p.add_argument("--carpeta", default=CARPETA_MODELOS)
    p.add_argument("--num-envs", type=int, default=NUM_ENVS)
    p.add_argument("--imprimir-cada", type=int, default=10, help="cada cuántas rondas")
    p.add_argument("--eval-cada", type=int, default=25, help="cada cuántas rondas (0 = nunca)")
    p.add_argument("--eval-pasos", type=int, default=256)
    p.add_argument("--rivales-eval", nargs="*", default=RIVALES_EVAL)
    p.add_argument("--hilos", type=int, default=None)
    return p.parse_args()


class Aprendiz:
    """Un algoritmo con su entorno, su registro y el rival (copia del otro) contra quien juega."""

    def __init__(self, nombre, algoritmo, estado):
        self.nombre = nombre
        self.algoritmo = algoritmo
        self.estado = estado
        self.registro = Registro(estado.lados)
        self.rival = None
        self.iteraciones = 0
        self.metricas = {}

    def preparar_rival(self, otro):
        """Copia congelada de la red actual del otro algoritmo."""
        if self.rival is None:
            self.rival = otro.algoritmo.crear_jugador(copy.deepcopy(otro.algoritmo.red),
                                                      f"copia de {otro.nombre}")
        self.rival.red.load_state_dict(otro.algoritmo.red.state_dict())
        self.rival.reiniciar()

    def entrenar(self, iteraciones):
        for _ in range(iteraciones):
            datos, self.metricas = self.algoritmo.iteracion(self.estado, self.rival)
            self.registro.agregar(datos)
            self.iteraciones += 1


def guardar(args, aprendiz, rival_nombre, sufijo=""):
    nombre = f"{aprendiz.algoritmo.nombre}_vs_{rival_nombre}_s{args.semilla}{sufijo}"
    ruta = os.path.join(args.carpeta, f"{nombre}.pt")
    guardar_modelo(ruta, aprendiz.algoritmo.red, **aprendiz.algoritmo.metadatos(),
                   modo="coentrenamiento", rival=rival_nombre, lados="ambos",
                   iteraciones=aprendiz.iteraciones, semilla=args.semilla)
    print(f"Modelo guardado en {ruta}")


def coentrenar(args, ppo, dreamer, env_eval):
    rivales = cargar_rivales_eval(args.rivales_eval, ppo.estado.n_acciones) if env_eval else []
    evaluar_ahora = bool(rivales) and args.eval_cada > 0

    def evaluar_ambos(ronda):
        for aprendiz in (ppo, dreamer):
            print(f"   {aprendiz.nombre}:")
            evaluar_contra_rivales(aprendiz.algoritmo, rivales, env_eval, args.eval_pasos,
                                   aprendiz.iteraciones)

    if evaluar_ahora:
        evaluar_ambos(0)

    inicio = time.time()
    for ronda in range(1, args.rondas + 1):
        ppo.preparar_rival(dreamer)
        ppo.entrenar(args.ppo_por_ronda)
        dreamer.preparar_rival(ppo)
        dreamer.entrenar(args.dreamer_por_ronda)

        if ronda % args.imprimir_cada == 0:
            print(f"── Ronda {ronda} ──")
            for aprendiz in (ppo, dreamer):
                print(f"{aprendiz.nombre:8s}", end="")
                imprimir_progreso(aprendiz.iteraciones, aprendiz.registro, aprendiz.metricas,
                                  inicio, modo=None, algoritmo=aprendiz.algoritmo)
                aprendiz.registro.reiniciar()

        if evaluar_ahora and ronda % args.eval_cada == 0:
            evaluar_ambos(ronda)


def main():
    args = leer_argumentos()
    fijar_semilla(args.semilla)
    torch.set_num_threads(args.hilos or hilos_por_defecto())
    print(f"Coentrenando PPO ({args.ppo_por_ronda} it/ronda) y Dreamer "
          f"({args.dreamer_por_ronda} it/ronda), {args.rondas} rondas, semilla {args.semilla}")

    entornos = [crear_entorno(args.num_envs), crear_entorno(args.num_envs)]
    env_eval = crear_entorno(args.num_envs) if args.eval_cada > 0 else None
    ppo = dreamer = None
    try:
        estado_ppo, estado_dreamer = Estado(entornos[0]), Estado(entornos[1])
        n_obs, n_acciones = estado_ppo.n_obs, estado_ppo.n_acciones
        ppo = Aprendiz("PPO", PPO(n_obs, n_acciones, estado_ppo.num_envs), estado_ppo)
        dreamer = Aprendiz("Dreamer", Dreamer(n_obs, n_acciones, estado_dreamer.num_envs),
                           estado_dreamer)
        coentrenar(args, ppo, dreamer, env_eval)
        guardar(args, ppo, "dreamer")
        guardar(args, dreamer, "ppo")
    except KeyboardInterrupt:
        print("\nCoentrenamiento interrumpido.")
        if ppo is not None and dreamer is not None:
            guardar(args, ppo, "dreamer", "_interrumpido")
            guardar(args, dreamer, "ppo", "_interrumpido")
    except Exception:
        print("Falló con este error:")
        traceback.print_exc()
    finally:
        for env in entornos + ([env_eval] if env_eval else []):
            env.close()


if __name__ == "__main__":
    main()
