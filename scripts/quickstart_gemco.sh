#!/usr/bin/env bash
# Delta_AU for your own replies on the public GEMCo test split.
#
#   bash scripts/quickstart_gemco.sh responses.jsonl
#
# responses.jsonl holds one row per measurement point of
# work/gemco.test.tasks.jsonl with at least record_id, conversation_id,
# target_turn_index, real_response and model_response. Without an argument the
# script stops after writing the measurement points, so you can generate your
# replies first (see README, "Generating replies").
#
# Optional: set LABELLER_BASE_URL (and LABELLER_API_KEY) to an
# OpenAI-compatible endpoint to add the HSS and VRM schemes; otherwise the
# index runs on OnCoCo alone.
set -euo pipefail

WORK=${WORK:-work}
GEMCO_DIR=${GEMCO_DIR:-GEMCo}
mkdir -p "$WORK"

if [ ! -d "$GEMCO_DIR" ]; then
    git clone --depth 1 https://github.com/th-nuernberg/GEMCo "$GEMCO_DIR"
fi

if [ ! -s "$WORK/gemco.test.tasks.jsonl" ]; then
    for sub in a b; do
        python -m register_audit.data gemco --gemco-dir "$GEMCO_DIR" --subcorpus "$sub" \
            --split test --out "$WORK/gemco-$sub.test.conversations.jsonl"
        python -m register_audit.data tasks "$WORK/gemco-$sub.test.conversations.jsonl" \
            --out "$WORK/gemco-$sub.test.tasks.jsonl"
    done
    cat "$WORK/gemco-a.test.tasks.jsonl" "$WORK/gemco-b.test.tasks.jsonl" > "$WORK/gemco.test.tasks.jsonl"
fi
echo "measurement points: $(wc -l < "$WORK/gemco.test.tasks.jsonl") -> $WORK/gemco.test.tasks.jsonl"

RESPONSES=${1:-}
if [ -z "$RESPONSES" ]; then
    echo "next: generate replies for these points, then rerun with the responses file"
    exit 0
fi

python -m register_audit.segment "$RESPONSES" --output "$WORK/segmented.jsonl"
python -m register_audit.oncoco "$WORK/segmented.jsonl" --output "$WORK/annotated.jsonl"

if [ -n "${LABELLER_BASE_URL:-}" ]; then
    rm -f "$WORK/annotated.hss.jsonl" "$WORK/annotated.hss.vrm.jsonl"
    python -m register_audit.annotate "$WORK/annotated.jsonl" --scheme hss --output "$WORK/annotated.hss.jsonl"
    python -m register_audit.annotate "$WORK/annotated.hss.jsonl" --scheme vrm --output "$WORK/annotated.hss.vrm.jsonl"
    FINAL="$WORK/annotated.hss.vrm.jsonl"
else
    FINAL="$WORK/annotated.jsonl"
fi

python -m register_audit.index "$FINAL" --per-code --json "$WORK/index.json"
