#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
name="$1"
sourcever="$2"
[[ "$name" =~ ^[[:alnum:]_-]+$ && "$sourcever" =~ ^[[:alnum:]_-]+$ ]]
export BLENDER_USER_CONFIG="$E/blconfig" BLENDER_USER_RESOURCES="$E/blresources" XDG_CONFIG_HOME="$E/blconfig" XDG_CACHE_HOME="$E/cache"
mkdir -p "$E/affine"
mkdir "$E/affine/$name"
"$BL" --background --factory-startup --disable-autoexec -t 1 --python-exit-code 1 --python "$E/affine_blender.py" -- "$name" "$sourcever" save
"$BL" --background --factory-startup --disable-autoexec -t 1 "$E/affine/$name/transport.blend" --python-exit-code 1 --python "$E/affine_blender.py" -- "$name" "$sourcever" reopen
