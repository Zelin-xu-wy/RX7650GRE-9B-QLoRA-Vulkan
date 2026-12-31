#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs state
if pgrep -f "$(pwd)/vk9b_wsl_tunnel.py" >/dev/null 2>&1; then
  echo "vk9b_wsl_tunnel already running pid=$(pgrep -f "$(pwd)/vk9b_wsl_tunnel.py" | head -1)"
else
  nohup python3 -u "$(pwd)/vk9b_wsl_tunnel.py" >> logs/vk9b_tunnel.log 2>&1 &
  echo $! > state/vk9b_tunnel.pid
  echo "vk9b_wsl_tunnel started pid=$(cat state/vk9b_tunnel.pid)"
fi
