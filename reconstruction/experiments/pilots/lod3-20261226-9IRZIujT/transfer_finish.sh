source env.sh
sha256sum -c freeze/discovery.sha256
sha256sum -c freeze/measure.sha256
for x in b_block/B002 industrial/B046 plymouth/B006;do
 q="$A/jobs/transfer/$x"
 if [[ -s "$q/fit3.json" ]]; then
   bash finish.sh "$q" > "$q/finish.log" 2>&1 && echo "DONE $x" || { echo "ERROR $x";tail -12 "$q/finish.log"; }
 else echo "WAIT $x";fi
done
