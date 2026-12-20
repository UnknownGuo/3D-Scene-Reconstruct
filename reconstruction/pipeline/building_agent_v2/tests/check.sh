#!/usr/bin/env bash
# No live provider calls. Real-scene mode also needs two verified local public flights.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
case "${1:-}" in ""|--with-scenes) ;; *) echo "Usage: bash tests/check.sh [--with-scenes]" >&2; exit 2;; esac
export BA_ROOT="$PWD"
export PY="${RECON_PYTHON:-$(command -v python3)}" BL="${RECON_BLENDER:-$(command -v blender)}"
export RECON_BLENDER="$BL" RECON_PYTHON="$PY"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PI_OFFLINE=1
unset OPENCODE_API_KEY OPENAI_API_KEY ANTHROPIC_API_KEY
test_home=$(mktemp -d)
readonly test_home
export HOME="$test_home" PI_CODING_AGENT_DIR="$test_home/pi"
trap 'rm -rf -- "$test_home"' EXIT
mkdir -p "$PI_CODING_AGENT_DIR"
test -x "$BL" && test -x "$PY"
test -x /usr/bin/bwrap
test -d node_modules
./agent hash >/dev/null
node --test tests/test_decision.mjs tests/test_ui.mjs
/usr/bin/python3 -B tests/test_ui_pty.py
"$PY" -B -m unittest discover -v -s tests -p test_supervisor.py
"$PY" -B -m unittest discover -v -s tests -p test_unattended.py
if [[ ${1:-} == --with-scenes ]]; then
    "$PY" -B tests/test_evidence.py -v
    for folder in tests/fixtures_scene tests/fixtures_evidence; do
        "$PY" -B src/evidence.py prepare vineyard/judge02:B002 "$folder/tower"
        "$PY" -B src/evidence.py prepare industrial/wide01:B045 "$folder/hall"
    done
    "$PY" -B tests/test_render.py -v
    "$PY" -B tests/test_scene.py -v
    "$PY" -B tests/test_isolation.py
    bash tests/run_local.sh
else
    "$PY" -B tests/test_evidence.py -v Contract
    "$PY" -B tests/test_render.py -v TestReview.test_projection TestReview.test_material_and_background \
        TestReview.test_inspection_views TestReview.test_invalid_inputs
    "$PY" -B tests/test_scene.py -v Tests.test_original_controls Tests.test_rejections \
        Tests.test_retained_and_replacement Tests.test_independent_edit_and_restore Tests.test_wrong_or_unsafe_source
fi
