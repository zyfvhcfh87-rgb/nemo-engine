#!/bin/bash
# Post-merge (dense-quant + spec-decode) real-weight matrix, locked runs.
cd /Users/razvan-constantinbotezatu/nemo-engine || exit 1
W=/Users/razvan-constantinbotezatu/nemo-engine/weights
N=./build/nemo
run() { # label, prompt file, extra args...
  local label="$1" pf="$2"; shift 2
  tools/realrun_lock.sh $N bench --weights-dir $W --backend metal --prompt-file "$pf" --tokens 64 --log-level warn --kernel-events off "$@" 2>/dev/null | tail -1 | jq -r --arg L "$label" '"\($L): decode \(.decode_tok_s) tok/s | p50 \(.ms_per_step.p50) ms | tok/step \(.mtp.tokens_per_step // 1) | acc \(.mtp.acceptance // 0) | status \(.status)"'
}
echo "== English prose (mtp_prompt_en.txt) =="
run "plain          " tools/mtp_prompt_en.txt
run "plain sw-dense-all" tools/mtp_prompt_en.txt --sw-dense all
run "spec mtp d1    " tools/mtp_prompt_en.txt --spec mtp --spec-depth 1
run "spec mtp d2    " tools/mtp_prompt_en.txt --spec mtp --spec-depth 2
echo "== code prompt =="
run "plain          " tools/spec_prompt_code.txt
run "spec mtp d1    " tools/spec_prompt_code.txt --spec mtp --spec-depth 1
echo "== repetitive prompt =="
run "plain          " tools/spec_prompt_repeat.txt
run "spec lookup d6 " tools/spec_prompt_repeat.txt --spec lookup --spec-depth 6
echo "== chat sanity (chat with --spec mtp) =="
printf 'Say hello in one short sentence.\n/quit\n' | tools/realrun_lock.sh $N chat --weights-dir $W --backend metal --log-level warn --max-tokens 40 --spec mtp 2>&1 | grep -v '^{' | tail -2 | cut -c1-200