#!/bin/bash
set -e
cd "$(dirname "$0")"
source venv/bin/activate
python fetch_data.py
git add nba_data
git commit -m "Update NBA game logs" || echo "No changes to commit"
git pull --rebase --autostash
git push
