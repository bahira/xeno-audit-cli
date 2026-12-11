#!/usr/bin/env bash
set -euo pipefail
REPO="${1:-bahira/xeno-lang}"
echo "=== REPO: $REPO ==="
gh repo view "$REPO" --json name,pushedAt,openIssues --jq '{name,pushedAt,openIssues:.openIssues.totalCount}'
echo "=== RECENT RUNS ==="
gh run list -R "$REPO" -L 5 --json databaseId,workflowName,status,conclusion,createdAt
echo "=== OPEN ISSUES ==="
gh issue list -R "$REPO" -s open -L 20 --json number,title,milestone
