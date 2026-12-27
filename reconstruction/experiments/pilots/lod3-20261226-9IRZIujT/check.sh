source env.sh
for x in "$@";do
 q="$A/$x"; "$BL" --background --factory-startup --disable-autoexec -t 2 --python-exit-code 7 --python "$A/src/check.py" -- "$q" > "$q/check.log" 2>&1 || tail -16 "$q/check.log"
done
