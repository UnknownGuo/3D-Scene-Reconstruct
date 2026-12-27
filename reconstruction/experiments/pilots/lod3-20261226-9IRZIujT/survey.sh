source env.sh
for name in village_farm/B049 village_farm/B081 industrial/B045 plymouth/B001; do
  "$PY" -u src/survey.py ${name%/*} ${name#*/} "$A/runs/$name" || exit 1
done
