#!/usr/bin/env bash
# Double-click this file in macOS Finder to launch Smart Folder Organizer at http://localhost:8501
set -euo pipefail

cd "$(dirname "$0")"

if [ ! -d ".venv" ]; then
  echo "First-time launch detected — running setup.sh..."
  bash ./setup.sh
fi

URL="http://localhost:8501"
echo "📂 Launching Smart Folder Organizer at $URL ..."

# Open browser automatically once the local server is up
(sleep 2 && open "$URL" 2>/dev/null || true) &

exec .venv/bin/streamlit run app.py --server.port 8501 --server.headless true
