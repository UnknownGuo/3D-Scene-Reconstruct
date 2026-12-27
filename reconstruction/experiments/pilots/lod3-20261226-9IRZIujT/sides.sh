source env.sh
for name in industrial/B045 village_farm/B049 village_farm/B081 plymouth/B001; do
  "$PY" -u src/elevations.py "$A/runs/$name"
done
