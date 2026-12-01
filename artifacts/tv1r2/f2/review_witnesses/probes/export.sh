set -euo pipefail
test "$(awk '/MemAvailable/{print $2}' /proc/meminfo)" -ge 12582912
for arm in e2768ea55 7a21f68e; do
  dest="/tmp/tv1rev2_${arm}"
  mkdir "$dest"
  git --no-optional-locks -C "$PWD" archive "$arm" | tar -xC "$dest"
  echo "$arm $(git --no-optional-locks rev-parse "$arm") export=$dest"
done
