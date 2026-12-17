#!/bin/bash
# realrun_lock.sh -- serialize REAL-WEIGHT nemo runs across parallel worktrees.
# Usage: tools/realrun_lock.sh <command...>
# Only ONE process may hold a real-weight run (RSS ~24-32 GB) at a time on this 64 GB Mac.
LOCK=/Users/razvan-constantinbotezatu/nemo-engine/.realrun.lockdir
WAIT_S=${REALRUN_WAIT:-1500}
i=0
while ! mkdir "$LOCK" 2>/dev/null; do
  sleep 3; i=$((i+3))
  if [ "$i" -ge "$WAIT_S" ]; then
    echo "realrun_lock: timeout after ${WAIT_S}s waiting for $LOCK (stale lock? owner: $(cat "$LOCK/owner" 2>/dev/null))" >&2
    exit 75
  fi
done
printf '%s pid=%s %s\n' "$(date '+%H:%M:%S')" "$$" "$1" > "$LOCK/owner" 2>/dev/null
trap 'rm -rf "$LOCK" 2>/dev/null' EXIT
"$@"
rc=$?
exit $rc