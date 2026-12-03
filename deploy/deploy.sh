#!/usr/bin/env bash
# Deploy Varuna (API + Fisher + Command) to Cloud Run. Run once on Thu/Fri as a test, again on the day.
#   export PROJECT_ID=...  REGION=asia-south1  GEMINI_API_KEY=...  FIREBASE_PROJECT_ID=...
#   export INVITE_CODE=...   FIREBASE_WEB_API_KEY=...  FIREBASE_AUTH_DOMAIN=...  FIREBASE_APP_ID=...
set -euo pipefail
: "${PROJECT_ID:?}" "${GEMINI_API_KEY:?}" "${FIREBASE_PROJECT_ID:?}" "${INVITE_CODE:?}"
REGION="${REGION:-asia-south1}"
cd "$(dirname "$0")/.."

gcloud config set project "$PROJECT_ID"
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com firestore.googleapis.com

# Firestore (idempotent; ignore "already exists")
gcloud firestore databases create --location="$REGION" --type=firestore-native 2>/dev/null || true

# 1) API. min-instances=1 keeps the proactive monitor loop and warm Gemini clients alive during judging.
gcloud run deploy varuna-api --source varuna_backend --region "$REGION" --allow-unauthenticated \
  --min-instances 1 --memory 1Gi --timeout 120 \
  --set-env-vars "VARUNA_ENV=production,VARUNA_STORE=firestore,GOOGLE_CLOUD_PROJECT=$PROJECT_ID,FIREBASE_PROJECT_ID=$FIREBASE_PROJECT_ID,GEMINI_API_KEY=$GEMINI_API_KEY,VARUNA_AUTHORITY_INVITE_CODES=$INVITE_CODE,VARUNA_ALLOW_DEV_AUTH=0"
API_URL=$(gcloud run services describe varuna-api --region "$REGION" --format 'value(status.url)')

# 2) UIs (static, config injected at container start from env)
UI_ENV="API_BASE_URL=$API_URL,DEV_AUTH=false,FB_API_KEY=${FIREBASE_WEB_API_KEY:-},FB_AUTH_DOMAIN=${FIREBASE_AUTH_DOMAIN:-},FB_PROJECT_ID=$FIREBASE_PROJECT_ID,FB_APP_ID=${FIREBASE_APP_ID:-}"
gcloud run deploy varuna-fisher  --source varuna_fisher  --region "$REGION" --allow-unauthenticated --set-env-vars "$UI_ENV"
gcloud run deploy varuna-command --source varuna_command --region "$REGION" --allow-unauthenticated --set-env-vars "$UI_ENV"
FISHER_URL=$(gcloud run services describe varuna-fisher  --region "$REGION" --format 'value(status.url)')
COMMAND_URL=$(gcloud run services describe varuna-command --region "$REGION" --format 'value(status.url)')

# 3) Lock CORS to the two UI origins (bug B6)
gcloud run services update varuna-api --region "$REGION" --update-env-vars "^|^CORS_ORIGINS=$FISHER_URL,$COMMAND_URL"

echo; echo "API:     $API_URL"; echo "Fisher:  $FISHER_URL"; echo "Command: $COMMAND_URL"
echo "Add both UI hostnames to Firebase Auth -> Authorized domains."
