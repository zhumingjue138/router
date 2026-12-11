#!/usr/bin/env bash
"$AGENTX_BIN" profile \
  --url http://127.0.0.1:18490 \
  --endpoint /v1/chat/completions \
  --model dsv41 \
  --tokenizer "$MODEL_PATH" \
  --tokenizer-trust-remote-code \
  --concurrency "$CONCURRENCY" \
  --random-seed 42 \
  --benchmark-duration 3600 \
  --public-dataset semianalysis_cc_traces_weka_062126 \
  --max-context-length 150000 \
  --export-level records \
  --output-artifact-dir "$RUN/artifacts"
agentx_status=$?
printf "%s\n" "$agentx_status" > "$RUN/agentx.exitcode"
exit "$agentx_status"
