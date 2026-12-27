#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
"$V" -B -m unittest -v test_objects test_batch test_dual test_delivery
