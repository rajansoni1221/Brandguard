#!/usr/bin/env bash
# Idempotent Phase 6 teardown script for BrandGuard Live.
# WARNING: Deletes Cloud Run service, Monitoring alert policies, Artifact Registry
# repository, Cloud Storage bucket & objects, Secret Manager secrets, and custom SAs.
#
# Usage:
#   ./infra/teardown.sh

set -euo pipefail

PROJECT_ID="${PROJECT_ID:-geminisprint26del-4656}"
REGION="${REGION:-asia-south1}"
SERVICE_NAME="${SERVICE_NAME:-brandguard-live}"
AR_REPO_NAME="${AR_REPO_NAME:-brandguard-live}"
BUCKET_NAME="${BUCKET_NAME:-${PROJECT_ID}-brandguard-assets}"

RUNTIME_SA_EMAIL="brandguard-runtime@${PROJECT_ID}.iam.gserviceaccount.com"
BUILDER_SA_EMAIL="brandguard-builder@${PROJECT_ID}.iam.gserviceaccount.com"

if [[ -z "${CLOUDSDK_PYTHON:-}" ]] && [[ -x "${HOME}/.local/share/uv/python/cpython-3.12.16-macos-aarch64-none/bin/python3.12" ]]; then
  export CLOUDSDK_PYTHON="${HOME}/.local/share/uv/python/cpython-3.12.16-macos-aarch64-none/bin/python3.12"
fi
if ! command -v gcloud >/dev/null 2>&1 && [[ -x "${HOME}/google-cloud-sdk/bin/gcloud" ]]; then
  export PATH="${HOME}/google-cloud-sdk/bin:${PATH}"
fi

echo "============================================================"
echo " BrandGuard Live — Teardown (${PROJECT_ID} / ${REGION})"
echo "============================================================"

# 1. Delete Cloud Run service
if gcloud run services describe "${SERVICE_NAME}" --region="${REGION}" --project="${PROJECT_ID}" --quiet >/dev/null 2>&1; then
  echo "# Deleting Cloud Run service ${SERVICE_NAME}"
  gcloud run services delete "${SERVICE_NAME}" --region="${REGION}" --project="${PROJECT_ID}" --quiet
fi

# 2. Delete Cloud Monitoring alert policies for BrandGuard Live
POLICY_NAMES="$(gcloud monitoring policies list --project="${PROJECT_ID}" --filter='displayName:"BrandGuard Live"' --format="value(name)" --quiet 2>/dev/null || true)"
for pol in ${POLICY_NAMES}; do
  echo "# Deleting Monitoring alert policy ${pol}"
  gcloud monitoring policies delete "${pol}" --project="${PROJECT_ID}" --quiet || true
done

# 3. Delete Artifact Registry repository
if gcloud artifacts repositories describe "${AR_REPO_NAME}" --location="${REGION}" --project="${PROJECT_ID}" --quiet >/dev/null 2>&1; then
  echo "# Deleting Artifact Registry repository ${AR_REPO_NAME}"
  gcloud artifacts repositories delete "${AR_REPO_NAME}" --location="${REGION}" --project="${PROJECT_ID}" --quiet
fi

# 4. Delete Cloud Storage bucket and all objects
if gcloud storage buckets describe "gs://${BUCKET_NAME}" --project="${PROJECT_ID}" --quiet >/dev/null 2>&1; then
  echo "# Deleting Cloud Storage bucket gs://${BUCKET_NAME}"
  gcloud storage rm --recursive "gs://${BUCKET_NAME}" --project="${PROJECT_ID}" --quiet
fi

# 5. Delete Secret Manager secrets
for secret_id in \
  "brandguard-workspace-key" \
  "brandguard-slack-signing-secret" \
  "brandguard-slack-bot-token" \
  "brandguard-teams-webhook-secret" \
  "brandguard-whatsapp-secret"; do
  if gcloud secrets describe "${secret_id}" --project="${PROJECT_ID}" --quiet >/dev/null 2>&1; then
    echo "# Deleting Secret Manager secret ${secret_id}"
    gcloud secrets delete "${secret_id}" --project="${PROJECT_ID}" --quiet
  fi
done

# 6. Delete custom service accounts
for sa in "${RUNTIME_SA_EMAIL}" "${BUILDER_SA_EMAIL}"; do
  if gcloud iam service-accounts describe "${sa}" --project="${PROJECT_ID}" --quiet >/dev/null 2>&1; then
    echo "# Deleting service account ${sa}"
    gcloud iam service-accounts delete "${sa}" --project="${PROJECT_ID}" --quiet
  fi
done

echo "Teardown complete. (Note: Firestore default database is retained unless manually deleted via console.)"
