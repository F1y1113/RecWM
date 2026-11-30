#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

python_bin="${PYTHON:-python}"
num_processes="${NPROC:-${GPUS:-4}}"
train_args=()
while (($#)); do
  case "$1" in
    --num-processes)
      if (($# < 2)); then
        echo '--num-processes requires a positive integer.' >&2
        exit 2
      fi
      shift
      num_processes=$1
      ;;
    --num-processes=*) num_processes=${1#*=} ;;
    -h|--help)
      printf '%s\n\n' 'Use --num-processes N to run one process per GPU (default 4).'
      exec "$python_bin" -m scripts.train --help
      ;;
    *) train_args+=("$1") ;;
  esac
  shift
done
if [[ ! "$num_processes" =~ ^[1-9][0-9]*$ ]]; then
  echo '--num-processes must be a positive integer.' >&2
  exit 2
fi
set -- ${train_args[@]+"${train_args[@]}"}
if [[ "$num_processes" != 1 ]]; then
  exec "$python_bin" -m torch.distributed.run --standalone --nproc-per-node "$num_processes" -m scripts.train "$@"
fi
exec "$python_bin" -m scripts.train "$@"
