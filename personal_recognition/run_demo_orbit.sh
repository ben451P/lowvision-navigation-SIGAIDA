#!/usr/bin/env bash
# Reproducible presentation demo on ORBIT videos (no camera needed).
# "Owner" = ORBIT collector P778. "Someone else" = P189 (keys) and P235 (wallet).
# Usage: bash run_demo_orbit.sh [path/to/orbit/validation]
set -euo pipefail
cd "$(dirname "$0")"
V="${1:-$HOME/Downloads/validation}"
PY="../.venv/bin/python"
OUT="results/demo"
DB="$OUT/demo_items.db"
mkdir -p "$OUT"
rm -f "$DB"

OTHER_KEYS_TEACH="$V/P189/keys/clutter/P189--keys--clutter--kTWsTv8oIXam4Ge8SKPu6KzCPJ5y6eN1tzZ4eCvzXpU"
OTHER_KEYS_TEST="$V/P189/keys/clutter/P189--keys--clutter--o-OQ3tAnGPM2My61RC_t2lIonk_VEdZwACaboV7XxZ4"

run_find() {  # name source tag
  "$PY" demo.py --db "$DB" find --name "$1" --source "$2" --save "$OUT/$3.mp4" \
    --events "$OUT/$3.jsonl" --summary "$OUT/$3.json" | grep -v "\[voice\]"
}

echo "== 1. Enroll the owner's keys and wallet from their 'clean' videos"
"$PY" demo.py --db "$DB" enroll --name "my keys" --category keys --source "$V/P778/keys/clean"
"$PY" demo.py --db "$DB" enroll --name "my wallet" --category wallet --source "$V/P778/wallet/clean"

echo "== 2. Find them in real rooms"
run_find "my keys" "$V/P778/keys/clutter" keys_owner
run_find "my wallet" "$V/P778/wallet/clutter" wallet_owner

echo "== 3. Someone else's keys and wallet (should NOT be called yours)"
run_find "my keys" "$OTHER_KEYS_TEST" keys_other_before
run_find "my wallet" "$V/P235/wallet/clutter" wallet_other

echo "== 4. User says 'no, that's not mine' once, on a different clip of the other keys"
"$PY" demo.py --db "$DB" correct --name "my keys" --source "$OTHER_KEYS_TEACH" --not-mine

echo "== 5. Same held-out clip of the other keys, and the owner's keys again"
run_find "my keys" "$OTHER_KEYS_TEST" keys_other_after
run_find "my keys" "$V/P778/keys/clutter" keys_owner_after

"$PY" demo.py --db "$DB" list
