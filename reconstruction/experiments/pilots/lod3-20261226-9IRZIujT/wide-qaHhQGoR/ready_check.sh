set -euo pipefail
W=$(cd "$(dirname "$0")" && pwd)
cd "$W/.."
source env.sh
for i in {1..60};do
 if [ -e "$A/jobs/$(basename "$W")/plymouth/B020/delivery.json" ];then
  "$PY" -u "$W/verify.py" --final
  exit
 fi
 sleep 2
done
exit 2
