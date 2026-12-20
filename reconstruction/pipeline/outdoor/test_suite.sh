#!/bin/bash
set -euo pipefail
cd "$X"
"$V" -m unittest -v test_outdoor
cd "$P"
"$V" -m unittest discover -v -s tests/v5
"$V" -m unittest discover -v -s tests/v5p
