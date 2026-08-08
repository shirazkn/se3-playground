#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
pkill -f "trunk serve" 2>/dev/null || true
trunk serve --port 8080 --open
