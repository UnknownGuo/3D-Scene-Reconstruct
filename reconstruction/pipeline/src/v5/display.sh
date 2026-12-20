#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
umask 077
export LIBGL_ALWAYS_SOFTWARE=1 XDG_RUNTIME_DIR=$(mktemp -d) PYTHONDONTWRITEBYTECODE=1
export XAUTHORITY="$XDG_RUNTIME_DIR/auth"
touch "$XAUTHORITY"
export DISPLAY=:$((200+$$%20000))
xauth -f "$XAUTHORITY" add "$DISPLAY" . "$(mcookie)"
"${RECON_XVFB:-Xvfb}" "$DISPLAY" -screen 0 1520x960x24 -auth "$XAUTHORITY" -nolisten tcp +extension GLX &
server=$!
trap 'kill "$server" 2>/dev/null || :; rm -f "$XAUTHORITY" "$XAUTHORITY"-*; rmdir "$XDG_RUNTIME_DIR" 2>/dev/null || :' EXIT
sleep .5
export PYTHONPATH=$PWD/src/rc5
export BL="${RECON_BLENDER:-blender}"
"$BL" -t 4 --factory-startup -noaudio --disable-autoexec -p 0 0 1510 930 --python-exit-code 1 -P src/v5/"$1".py -- "${@:2}"
