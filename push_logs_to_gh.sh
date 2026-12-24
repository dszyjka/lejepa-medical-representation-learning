#!/usr/bin/env bash

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd)"

usage() {
    echo "Usage: $0 <commit_msg>"
}

if [ $# -ne 1 ]; then
    usage >&2
    exit 1
fi

COMMIT_MSG="$1"

git -C "$SCRIPT_DIR" add -- output/emphysema/logs/
git -C "$SCRIPT_DIR" commit -m "$COMMIT_MSG"
git -C "$SCRIPT_DIR" push origin master
