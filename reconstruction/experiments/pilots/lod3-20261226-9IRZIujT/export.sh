source env.sh
for x in "$@";do
  q="$A/$x"
  "$BL" --background --factory-startup --disable-autoexec -t 2 --python-exit-code 7 --python "$A/src/assemble.py" -- "$q" > "$q/blender.log" 2>&1 || tail -20 "$q/blender.log"
done
