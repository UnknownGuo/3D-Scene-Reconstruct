source env.sh
"$PY" -u src/vision.py "$A/runs/$1" "${2:-roof}"
