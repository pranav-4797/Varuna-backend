#!/bin/sh
# Writes config.js from environment at container start (same image, any environment).
cat > /usr/share/nginx/html/config.js <<JS
window.VARUNA_CONFIG = {
  API_BASE: "${API_BASE_URL:-http://localhost:8000}",
  DEV_AUTH: ${DEV_AUTH:-false},
  FIREBASE: { apiKey: "${FB_API_KEY:-}", authDomain: "${FB_AUTH_DOMAIN:-}", projectId: "${FB_PROJECT_ID:-}", appId: "${FB_APP_ID:-}" }
};
JS
