#!/usr/bin/env bash
# Entrena los 8 modelos del torneo para las semillas indicadas.
#
#   bash entrenar_todo.sh 1 2 3
#
# Corre dos filas de trabajo al mismo tiempo (PPO usa la CPU y Dreamer la GPU):
#   fila 1: PPO vs_aleatorio, selfplay, liga (500 it) y después el coentrenamiento
#   fila 2: Dreamer vs_aleatorio, selfplay, liga (1000 it)
# Se salta los modelos que ya existen, así que se puede volver a lanzar sin repetir trabajo.
# La salida de cada entrenamiento queda en logs/<nombre>.log  (ver en vivo: tail -f logs/<nombre>.log)

set -u
cd "$(dirname "$0")"
mkdir -p logs
export PYTHONUNBUFFERED=1
CARPETA=agentes_entrenados

if [ $# -eq 0 ]; then
  echo "Uso: bash entrenar_todo.sh SEMILLA [SEMILLA ...]   (por ejemplo: bash entrenar_todo.sh 1 2 3)"
  exit 1
fi

avisar() { echo "$(date '+%d/%m %H:%M')  $*"; }

entrenar() {  # algoritmo modo iteraciones semilla
  local nombre="$1_$2_s$4"
  if [ -f "$CARPETA/$nombre.pt" ]; then
    avisar "Ya existe $nombre, lo salto"
    return
  fi
  avisar "Empieza $nombre"
  env -u DISPLAY python entrenar.py --algoritmo "$1" --modo "$2" --iteraciones "$3" \
      --semilla "$4" > "logs/$nombre.log" 2>&1
  if [ -f "$CARPETA/$nombre.pt" ]; then avisar "Termina $nombre"
  else avisar "FALLÓ $nombre (revisa logs/$nombre.log)"; fi
}

coentrenar() {  # semilla
  if [ -f "$CARPETA/ppo_vs_dreamer_s$1.pt" ] && [ -f "$CARPETA/dreamer_vs_ppo_s$1.pt" ]; then
    avisar "Ya existe el coentrenamiento s$1, lo salto"
    return
  fi
  avisar "Empieza coentrenamiento s$1"
  env -u DISPLAY python coentrenar.py --semilla "$1" > "logs/coentrenamiento_s$1.log" 2>&1
  if [ -f "$CARPETA/dreamer_vs_ppo_s$1.pt" ]; then avisar "Termina coentrenamiento s$1"
  else avisar "FALLÓ coentrenamiento s$1 (revisa logs/coentrenamiento_s$1.log)"; fi
}

fila_ppo() {
  for s in "$@"; do
    for modo in vs_aleatorio selfplay liga; do entrenar ppo "$modo" 500 "$s"; done
  done
  for s in "$@"; do coentrenar "$s"; done
}

fila_dreamer() {
  for s in "$@"; do
    for modo in vs_aleatorio selfplay liga; do entrenar dreamer "$modo" 1000 "$s"; done
  done
}

avisar "Semillas: $*"
fila_ppo "$@" &
fila_dreamer "$@" &
wait
avisar "Listo. Siguiente paso:  python torneo.py --semilla N  (para cada semilla)"
