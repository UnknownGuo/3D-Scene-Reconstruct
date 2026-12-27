source env.sh
for x in village_farm/B049 village_farm/B081 industrial/B045 plymouth/B001; do
 "$PY" -u src/fit3.py "$A/runs/$x"
 "$PY" -u src/measure3.py "$A/runs/$x"
done
