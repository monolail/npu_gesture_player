#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
echo "========================================================"
echo " [NPU Gesture Player 최종본] 한글UI / 커스텀ON·OFF / 4초종료 / OK+MLP"
echo "========================================================"
if [ -f "$HOME/Workspace/dx-all-suite/dx-runtime/venv-dx-runtime/bin/activate" ]; then
  source "$HOME/Workspace/dx-all-suite/dx-runtime/venv-dx-runtime/bin/activate"
fi
python3 main.py -i "${1:-0}" "${@:2}"
