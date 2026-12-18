#!/bin/bash
# dq_lock.sh -- tools/realrun_lock.sh with a 0.2 s poll (same lock dir, same protocol: one
# real-weight nemo process at a time across worktrees). The 3 s poll of realrun_lock.sh
# lost every race against a worktree running locked jobs back to back.
LOCK=/Users/razvan-constantinbotezatu/nemo-engine/.realrun.lockdir
WAIT_S=${REALRUN_WAIT:-3000}
start=$(date +%s)
while ! mkdir "$LOCK" 2>/dev/null; do
  sleep 0.2
  if [ $(( $(date +%s) - start )) -ge "$WAIT_S" ]; then
    echo "dq_lock: timeout after ${WAIT_S}s waiting for $LOCK (owner: $(cat "$LOCK/owner" 2>/dev/null))" >&2
    exit 75
  fi
done
printf '%s pid=%s %s\n' "$(date '+%H:%M:%S')" "$$" "$1" > "$LOCK/owner" 2>/dev/null
trap 'rm -rf "$LOCK" 2>/dev/null' EXIT
"$@"
exit $?
