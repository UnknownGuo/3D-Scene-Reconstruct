source env.sh
for x in "$@";do
 q="$A/$x"; "$BL" --background --factory-startup --disable-autoexec -t 3 --python-exit-code 7 --python "$A/src/render3.py" -- "$q" > "$q/render.log" 2>&1 || tail -16 "$q/render.log"
done
