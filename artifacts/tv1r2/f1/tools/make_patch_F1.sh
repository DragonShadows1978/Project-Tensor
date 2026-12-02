#!/usr/bin/env bash
set -euo pipefail
wt="$1"; list="$2"; out="$3"; tmp="$4"
cd "$wt"
: > "$out.tmp"
while IFS= read -r path; do
  [ -z "$path" ] && continue
  if git cat-file -e "HEAD:$path" 2>/dev/null; then
    git show "HEAD:$path" > "$tmp/old"
    diff -u --label "a/$path" --label "b/$path" "$tmp/old" "$path" >> "$out.tmp" || [ $? -eq 1 ]
  else
    diff -u --label /dev/null --label "b/$path" /dev/null "$path" >> "$out.tmp" || [ $? -eq 1 ]
  fi
done < "$list"
mv "$out.tmp" "$out"
