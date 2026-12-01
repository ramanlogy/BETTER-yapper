#!/usr/bin/env bash
# Start Better Yapper at http://127.0.0.1:8765
# Settings come from .env in this folder (copy .env.example to .env). Add --no-browser to skip opening a tab.
cd "$(dirname "$0")"
VENV=../.venv
if [ ! -d "$VENV" ]; then python3 -m venv "$VENV" && "$VENV/bin/pip" install -r requirements.txt; fi
if [ -f .env ]; then set -a; . ./.env; set +a; fi

if [ "$BY_PUBLIC" = "1" ]; then
  echo "Mode: PUBLIC (accounts, limits, Paddle; personal pages hidden)"
  [ -z "$PADDLE_CLIENT_TOKEN" ] && echo "  Paddle: not set up yet, the Pro button will say payments are coming soon"
else
  echo "Mode: personal (only you)"
fi
if [ -n "$ANTHROPIC_API_KEY" ]; then echo "Guides: Claude (API key)"
elif [ "$BY_PUBLIC" = "1" ]; then echo "Guides: free rule-based guide (no API key set)"
else echo "Guides: Claude Code (your own subscription, personal mode only)"; fi

[ "$1" != "--no-browser" ] && (sleep 3 && xdg-open "http://127.0.0.1:${BY_PORT:-8765}" >/dev/null 2>&1) &
exec "$VENV/bin/python" server.py
