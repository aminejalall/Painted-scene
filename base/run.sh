#!/usr/bin/env bash
# make SCRIPT OUT, score TARGET MINE [OTHERS], draft|final NAME, view MODE NAME, paint IN OUT, compare IMAGE   (see README.md)
set -e; cd "$(dirname "$0")"; SKILL="${SKILL:-$HOME/.claude/skills/painted-scene}"; SCENE="${SCENE:-leap/scene2.py}"
if [ -z "$BLENDER" ]; then BLENDER="$(command -v blender || ls -d "/c/Program Files/Blender Foundation/"*/blender.exe "/Applications/Blender.app/Contents/MacOS/Blender" 2>/dev/null | sort -V | tail -1)"; fi
py() {   # a Python with numpy, OpenCV, scipy and numba; makes one on first use
  if [ -z "$PY" ]; then
    for c in "$HOME/.cache/painted-scene/Scripts/python.exe" "$HOME/.cache/painted-scene/bin/python" python3 python; do "$c" -c "import cv2,numpy,scipy,numba" 2>/dev/null && { PY="$c"; break; }; done
  fi
  if [ -z "$PY" ]; then echo "first run: installing numpy, opencv-python, scipy and numba in ~/.cache/painted-scene"; python -m venv "$HOME/.cache/painted-scene"; PY="$HOME/.cache/painted-scene/bin/python"; [ -e "$PY" ] || PY="$HOME/.cache/painted-scene/Scripts/python.exe"; "$PY" -m pip -q install numpy opencv-python scipy numba; fi
}
render() { rm -f "$5"; "$BLENDER" -b -P "$SCENE" -- "$1" $2 "$3" "$5" "$4" > render.log 2>&1 || true; [ -s "$5" ] || { echo "render failed:"; grep -E "Error|Traceback|line [0-9]" render.log | grep -v HIP | head -20; exit 1; }; }
case "$1" in
  make) py; "$PY" "$2" "$3";;
  score) py; shift; "$PY" studio/score.py "$@";;
  draft) py; render hero "${SIZE:-1280 720}" 32 .6 "$2_raw.png"; "$PY" leap/paint2.py "$2_raw.png" "$2.png";;
  final) py; render hero "${SIZE:-1280 720}" 110 1.2 "$2_raw.png"; "$PY" leap/paint2.py "$2_raw.png" "$2.png";;
  view) render "$2" "${SIZE:-900 506}" 24 .7 "$3.png";;
  paint) py; "$PY" leap/paint2.py "$2" "$3";;
  compare) py; "$PY" compare.py "$SKILL/look" "$2";;
  *) sed -n 2p "$0"; exit 1;;
esac
