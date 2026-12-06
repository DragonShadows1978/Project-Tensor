#!/usr/bin/env bash
# DS1 r14 tri runner (night start: not before 22:14 today, since daytime outside load runs 15-28 against ~5 at night; start wait until no Tensor seat; block gate + L170 quiet gate per line; stop at the first line that misses exit 0).
set -u
S=${LEAD_SCRATCH:?}
cd "$S" || exit 2
t=$(( $(date -d 'today 22:14' +%s) - $(date +%s) )); [ "$t" -gt 0 ] && { echo "night start: sleeping $t s $(date -Is)"; sleep "$t"; }
exec python3 -u "$S/ds1_lead_lines_r14.py" abc42a92c31efa3015231d931e4c890c59f3e67d4d3df6f7d0c856bb12bcd0a6
