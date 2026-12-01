#!/usr/bin/env bash
# Start Better Yapper at http://127.0.0.1:8765
cd "$(dirname "$0")"
VENV=../.venv
if [ ! -d "$VENV" ]; then python3 -m venv "$VENV" && "$VENV/bin/pip" install -r requirements.txt; fi
if [ -n "$ANTHROPIC_API_KEY" ]; then echo "Coaching via: Anthropic API key"; else echo "Coaching via: Claude Code (your Claude subscription). Set ANTHROPIC_API_KEY to use the API instead."; fi
(sleep 3 && xdg-open http://127.0.0.1:8765 >/dev/null 2>&1) &
exec "$VENV/bin/python" server.py
