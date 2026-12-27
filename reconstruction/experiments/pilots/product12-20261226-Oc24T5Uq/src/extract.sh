set -eu
function export_blender_source {
  nice -n 12 "$BL" -b --factory-startup -t 3 --disable-autoexec "$2" --python-exit-code 5 --python "$P/src/extract.py" -- "$1"
}
for s in b_block village_farm reservoir;do export_blender_source "$s"_m44 "$M44/output/models/$s"_M4.blend;done
export_blender_source pond_bridge_trial "$M44/output/trials/pond_bridge_trial.blend"
export_blender_source a_full "$A/products/A/scene.blend"
for s in $SITES;do if [ "$s" != "a_full" ];then export_blender_source "$s" "$SIX/$s/model.blend";fi;done
