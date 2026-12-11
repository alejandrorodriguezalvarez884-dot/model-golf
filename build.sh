#!/bin/sh
# Genera la página del ranking en site/. Solo necesita Python 3.11 o posterior,
# sin instalar nada: es el comando de build de Cloudflare Pages.
set -e
REPO_URL="${REPO_URL:-https://github.com/alejandrorodriguezalvarez884-dot/model-golf}"
PYTHONPATH=src python3 -m modelgolf.leaderboard --results results --out site --repo "$REPO_URL"
