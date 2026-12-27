source env.sh
while read -r which;do
  sha256sum -c freeze/discovery.sha256 || exit 2
  ONLY_FIT=1 ./agent "$which" transfer > logs/transfer-${which#*/} 2>&1 && echo "SUCCESS $which" || echo "FAIL $which"
done <freeze/new_buildings.txt
