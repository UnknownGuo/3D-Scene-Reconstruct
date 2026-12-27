#!/bin/bash
case "$1" in hall|tower|home|village) ;; *) exit 63 ;; esac
if [[ "$1" == village ]];then
  export CORE="$CA/auto" PYTHONPATH="$X/src:$CA/auto"
fi
if [[ "$1" != hall ]];then
  "$V" -c 'import json; assert json.load(open("runs/hall/decision.json"))["development_ready"]'
fi
cd "$X/runs/$1"
