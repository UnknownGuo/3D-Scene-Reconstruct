source env.sh
for f in "$@";do
 src="$A/$f"
 q="$A/jobs/guard/${f##*/}"
 mkdir "$q"
 for y in source.json surface.npz fit3.json side_sources.json rescan_inputs.json; do
   if [[ -s "$src/$y" ]];then cp -p "$src/$y" "$q/";fi
 done
 bash finish.sh "$q" > "$q/finish.log" 2>&1 && echo "DONE $q" || { echo "ERROR $q";tail -12 "$q/finish.log"; }
done
