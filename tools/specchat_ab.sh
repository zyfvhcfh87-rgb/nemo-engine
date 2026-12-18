#!/bin/bash
# specchat_ab.sh -- one locked real-weight run of a prompt class, one TSV result line.
# Usage: tools/specchat_ab.sh <binary> <label> <class> <temp> <seed> [extra nemo flags...]
#   class: prose | mixed   -> chat --prompt-file tools/chat_prompt_<class>.txt (real chat template,
#                             reasoning on), --max-tokens $TOKENS
#          code | code2 | rep | en -> bench raw-text completion of tools/spec_prompt_*.txt /
#                             tools/mtp_prompt_en.txt, --prompt 512 --tokens $TOKENS
# Snapshot: worktree-local build/ab_snap.<class>.bin (never the shared ~/.cache one). Measurement
# runs freeze it (--arena-warm-save off) unless WARM=1 (prompt-hot warmup, save on).
# Output: label class temp seed tok/s tok/step acc steps mtp_steps mtp2 plain lookup mtp_cd gen p50 status
set -u
BIN=$1 LABEL=$2 CLASS=$3 TEMP=$4 SEED=$5; shift 5
cd "$(dirname "$0")/.." || exit 1
W=/Users/razvan-constantinbotezatu/nemo-engine/weights
TOKENS=${TOKENS:-128}
SNAP="--arena-warm-file build/ab_snap.$CLASS.bin"
SAVE="--arena-warm-save off"; [ "${WARM:-0}" = 1 ] && SAVE="--arena-warm-save on"
COMMON="--weights-dir $W --backend metal --log-level warn --kernel-events off $SNAP $SAVE --temp $TEMP --seed $SEED"
case "$CLASS" in
  prose|mixed) CMD="chat --prompt-file tools/chat_prompt_$CLASS.txt --max-tokens $TOKENS" ;;
  code) CMD="bench --prompt-file tools/spec_prompt_code.txt --prompt 512 --tokens $TOKENS" ;;
  code2) CMD="bench --prompt-file tools/spec_prompt_code2.txt --prompt 512 --tokens $TOKENS" ;;
  rep) CMD="bench --prompt-file tools/spec_prompt_repeat.txt --prompt 512 --tokens $TOKENS" ;;
  en) CMD="bench --prompt-file tools/mtp_prompt_en.txt --prompt 512 --tokens $TOKENS" ;;
  *) echo "unknown class $CLASS" >&2; exit 2 ;;
esac
# shellcheck disable=SC2086
tools/realrun_lock.sh "$BIN" $CMD $COMMON "$@" < /dev/null 2>/dev/null | tail -1 |
  jq -r --arg L "$LABEL" --arg C "$CLASS" --arg T "$TEMP" --arg S "$SEED" '[$L, $C, $T, $S,
    (.decode_tok_s*100|round/100), ((.mtp.tokens_per_step // 1)*1000|round/1000), ((.mtp.acceptance // 0)*1000|round/1000),
    .steps, (.mtp.auto.mtp_steps // 0), (.mtp.auto.mtp2_steps // 0), (.mtp.auto.plain_steps // 0),
    (.mtp.auto.lookup_steps // 0), (.mtp.auto.mtp_cooldowns // 0), .generated_tokens,
    (.ms_per_step.p50*100|round/100), .status] | @tsv'
