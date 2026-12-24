#!/bin/bash
# shellcheck source=client/scripts/client_env.sh
source "$(dirname -- "${BASH_SOURCE[0]}")/client_env.sh" || exit 1

echo "Starting P-1 batch testing on $(wc -l < data/numbers.txt.pm1) numbers"
echo "Results will be logged to data/factors_found.txt"
echo "=========================================="

count=0
total=$(wc -l < data/numbers.txt.pm1)

while IFS= read -r number <&3; do
    # Strip whitespace and carriage returns (handles Windows line endings)
    number=$(echo "$number" | tr -d '\r' | xargs)

    # Skip empty lines
    if [ -z "$number" ]; then
        continue
    fi

    count=$((count + 1))
    echo "[$count/$total] Starting P-1 on $(echo $number | cut -c1-20)...$(echo $number | cut -c-20) ($(echo ${#number}) digits)"

    "$PYTHON" ecm_wrapper.py --composite "$number" --method pm1 -v --submit

    echo "[$count/$total] Completed P-1 test"
    echo "---"
done 3< data/numbers.txt.pm1

echo "P-1 batch testing complete!"
echo "Check data/factors_found.txt for any discovered factors."
