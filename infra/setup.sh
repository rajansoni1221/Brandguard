#!/usr/bin/env bash
# Idempotent Phase 2 GCP infrastructure bootstrap script for BrandGuard Live.
# Lab-friendly: logs [WARN] instead of aborting if project-level IAM or Billing
# Account permissions are restricted by a @gcplab.me sandbox, and grants
# resource-level GCS/Secret access to the fallback compute SA when needed.
#
# Usage:
#   ./infra/setup.sh

set -euo pipefail

# --- Configuration (defaults from Phase 1/2 user confirmation) ---
PROJECT_ID="${PROJECT_ID:-geminisprint26del-4656}"
REGION="${REGION:-asia-south1}"
BILLING_ACCOUNT_ID="${BILLING_ACCOUNT_ID:-019339-F397EE-C0779D}"
ALERT_EMAIL="${ALERT_EMAIL:-devstar4656@gcplab.me}"
BUDGET_USD="${BUDGET_USD:-5.00}"
BUDGET_DISPLAY_NAME="BrandGuard Live Monthly Cap"

RUNTIME_SA_NAME="brandguard-runtime"
RUNTIME_SA_EMAIL="${RUNTIME_SA_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"
BUILDER_SA_NAME="brandguard-builder"
BUILDER_SA_EMAIL="${BUILDER_SA_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"

BUCKET_NAME="${BUCKET_NAME:-${PROJECT_ID}-brandguard-assets}"
AR_REPO_NAME="${AR_REPO_NAME:-brandguard-live}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LIFECYCLE_FILE="${SCRIPT_DIR}/lifecycle.json"
AR_POLICY_FILE="${SCRIPT_DIR}/ar-cleanup-policy.json"

# Ensure gcloud uses standalone Python if macOS system python3 shim is uninitialized
if [[ -z "${CLOUDSDK_PYTHON:-}" ]]; then
  for py_cand in \
    "${HOME}/.local/share/uv/python/cpython-3.12.16-macos-aarch64-none/bin/python3.12" \
    "${HOME}/.local/bin/python3.12" \
    "${HOME}/.local/bin/python3"; do
    if [[ -x "${py_cand}" ]]; then
      export CLOUDSDK_PYTHON="${py_cand}"
      break
    fi
  done
fi

if ! command -v gcloud >/dev/null 2>&1; then
  if [[ -x "${HOME}/google-cloud-sdk/bin/gcloud" ]]; then
    export PATH="${HOME}/google-cloud-sdk/bin:${PATH}"
  else
    echo "ERROR: gcloud CLI not found on PATH. Install Google Cloud CLI first." >&2
    exit 1
  fi
fi

# Helper: print a one-line comment and the exact command before running it
run_cmd() {
  local comment="$1"
  shift
  echo ""
  echo "# ${comment}"
  printf '$ %s' "$1"
  for arg in "${@:2}"; do
    printf ' %q' "${arg}"
  done
  printf '\n'
  "$@"
}

echo "============================================================"
echo " BrandGuard Live — GCP Bootstrap (${PROJECT_ID} / ${REGION})"
echo "============================================================"

# 1. Verify active gcloud authentication
ACTIVE_ACCOUNT="$(gcloud auth list --filter="status:ACTIVE" --format="value(account)" --quiet 2>/dev/null || true)"
if [[ -z "${ACTIVE_ACCOUNT}" ]]; then
  echo "ERROR: No active gcloud account. Run: gcloud auth login" >&2
  exit 1
fi
echo "# Authenticated as: ${ACTIVE_ACCOUNT}"

# 2. Set default project and Cloud Run region in gcloud config
run_cmd "Set active GCP project to ${PROJECT_ID}" \
  gcloud config set project "${PROJECT_ID}" --quiet

run_cmd "Set default Cloud Run region to ${REGION}" \
  gcloud config set run/region "${REGION}" --quiet

# 3. Enable required Google Cloud APIs
run_cmd "Enable Cloud Run, Artifact Registry, Cloud Build, Vertex AI, Firestore, Storage, Secret Manager, Monitoring, Logging, and Billing Budgets APIs" \
  gcloud services enable \
    run.googleapis.com \
    artifactregistry.googleapis.com \
    cloudbuild.googleapis.com \
    aiplatform.googleapis.com \
    firestore.googleapis.com \
    storage.googleapis.com \
    secretmanager.googleapis.com \
    monitoring.googleapis.com \
    logging.googleapis.com \
    cloudresourcemanager.googleapis.com \
    billingbudgets.googleapis.com \
    --project="${PROJECT_ID}" \
    --quiet

# 4. Create dedicated least-privilege service accounts (never use default compute SA unless lab-blocked)
if ! gcloud iam service-accounts describe "${RUNTIME_SA_EMAIL}" --project="${PROJECT_ID}" --quiet >/dev/null 2>&1; then
  run_cmd "Create dedicated Cloud Run runtime service account (${RUNTIME_SA_NAME})" \
    gcloud iam service-accounts create "${RUNTIME_SA_NAME}" \
      --display-name="BrandGuard Live Cloud Run Runtime" \
      --description="Least-privilege runtime SA for BrandGuard Live on Cloud Run" \
      --project="${PROJECT_ID}" \
      --quiet
else
  echo "# Service account ${RUNTIME_SA_EMAIL} already exists (skipping create)"
fi

if ! gcloud iam service-accounts describe "${BUILDER_SA_EMAIL}" --project="${PROJECT_ID}" --quiet >/dev/null 2>&1; then
  run_cmd "Create dedicated Cloud Build CI/CD service account (${BUILDER_SA_NAME})" \
    gcloud iam service-accounts create "${BUILDER_SA_NAME}" \
      --display-name="BrandGuard Live Cloud Build Deployer" \
      --description="Least-privilege CI/CD SA for building and deploying BrandGuard Live" \
      --project="${PROJECT_ID}" \
      --quiet
else
  echo "# Service account ${BUILDER_SA_EMAIL} already exists (skipping create)"
fi

# Determine fallback lab compute SA in case project-level IAM is restricted
PROJECT_NUMBER="$(gcloud projects describe "${PROJECT_ID}" --format="value(projectNumber)" --quiet)"
FALLBACK_COMPUTE_SA="${PROJECT_NUMBER}-compute@developer.gserviceaccount.com"
PROJECT_IAM_BLOCKED="false"

# 5. Bind least-privilege IAM roles to runtime SA (non-fatal if lab account lacks projectIamAdmin)
for role in \
  "roles/aiplatform.user" \
  "roles/datastore.user" \
  "roles/logging.logWriter" \
  "roles/monitoring.metricWriter"; do
  echo ""
  echo "# Grant ${role} to ${RUNTIME_SA_NAME} on project ${PROJECT_ID}"
  if ! gcloud projects add-iam-policy-binding "${PROJECT_ID}" \
      --member="serviceAccount:${RUNTIME_SA_EMAIL}" \
      --role="${role}" \
      --condition=None \
      --quiet >/dev/null 2>&1; then
    echo "[WARN] Could not bind ${role} on project ${PROJECT_ID} (lab account lacks resourcemanager.projects.setIamPolicy)."
    PROJECT_IAM_BLOCKED="true"
  fi
done

# 6. Bind least-privilege IAM roles to builder SA (non-fatal in lab sandbox)
for role in \
  "roles/artifactregistry.writer" \
  "roles/cloudbuild.builds.builder" \
  "roles/logging.logWriter" \
  "roles/run.developer"; do
  echo ""
  echo "# Grant ${role} to ${BUILDER_SA_NAME} on project ${PROJECT_ID}"
  if ! gcloud projects add-iam-policy-binding "${PROJECT_ID}" \
      --member="serviceAccount:${BUILDER_SA_EMAIL}" \
      --role="${role}" \
      --condition=None \
      --quiet >/dev/null 2>&1; then
    echo "[WARN] Could not bind ${role} to ${BUILDER_SA_NAME} (lab account lacks resourcemanager.projects.setIamPolicy)."
  fi
done

echo ""
echo "# Allow ${BUILDER_SA_NAME} to attach ${RUNTIME_SA_NAME} during Cloud Run deployments"
if ! gcloud iam service-accounts add-iam-policy-binding "${RUNTIME_SA_EMAIL}" \
    --member="serviceAccount:${BUILDER_SA_EMAIL}" \
    --role="roles/iam.serviceAccountUser" \
    --project="${PROJECT_ID}" \
    --quiet >/dev/null 2>&1; then
  echo "[WARN] Could not add serviceAccountUser binding on ${RUNTIME_SA_EMAIL}."
fi

EFFECTIVE_RUNTIME_SA="${RUNTIME_SA_EMAIL}"
if [[ "${PROJECT_IAM_BLOCKED}" == "true" ]]; then
  EFFECTIVE_RUNTIME_SA="${FALLBACK_COMPUTE_SA}"
  echo ""
  echo "[WARN] Lab fallback active: Cloud Run will use pre-authorized compute SA (${EFFECTIVE_RUNTIME_SA}) for Vertex AI & Firestore."
fi

# 7. Create Cloud Storage bucket in asia-south1 with UBLA, PAP, zero soft-delete, and 7-day lifecycle
if ! gcloud storage buckets describe "gs://${BUCKET_NAME}" --project="${PROJECT_ID}" --quiet >/dev/null 2>&1; then
  run_cmd "Create Cloud Storage bucket gs://${BUCKET_NAME} in ${REGION} with UBLA, PAP, and 7-day TTL lifecycle" \
    gcloud storage buckets create "gs://${BUCKET_NAME}" \
      --project="${PROJECT_ID}" \
      --location="${REGION}" \
      --default-storage-class=STANDARD \
      --uniform-bucket-level-access \
      --public-access-prevention \
      --soft-delete-duration=0 \
      --lifecycle-file="${LIFECYCLE_FILE}" \
      --quiet
else
  echo "# Bucket gs://${BUCKET_NAME} already exists; ensuring lifecycle and access policies are current"
  run_cmd "Update lifecycle policy on existing bucket gs://${BUCKET_NAME}" \
    gcloud storage buckets update "gs://${BUCKET_NAME}" \
      --project="${PROJECT_ID}" \
      --uniform-bucket-level-access \
      --public-access-prevention \
      --soft-delete-duration=0 \
      --lifecycle-file="${LIFECYCLE_FILE}" \
      --quiet
fi

run_cmd "Grant runtime SA (${RUNTIME_SA_NAME}) object-level read/write/delete access on gs://${BUCKET_NAME}" \
  gcloud storage buckets add-iam-policy-binding "gs://${BUCKET_NAME}" \
    --member="serviceAccount:${RUNTIME_SA_EMAIL}" \
    --role="roles/storage.objectUser" \
    --project="${PROJECT_ID}" \
    --quiet >/dev/null

if [[ "${PROJECT_IAM_BLOCKED}" == "true" ]]; then
  run_cmd "Grant lab fallback SA (${FALLBACK_COMPUTE_SA}) objectUser on gs://${BUCKET_NAME}" \
    gcloud storage buckets add-iam-policy-binding "gs://${BUCKET_NAME}" \
      --member="serviceAccount:${FALLBACK_COMPUTE_SA}" \
      --role="roles/storage.objectUser" \
      --project="${PROJECT_ID}" \
      --quiet >/dev/null
fi

# 8. Create Cloud Firestore Native database in asia-south1
if ! gcloud firestore databases describe --database="(default)" --project="${PROJECT_ID}" --quiet >/dev/null 2>&1; then
  run_cmd "Create Firestore Native database (default) in ${REGION}" \
    gcloud firestore databases create \
      --database="(default)" \
      --location="${REGION}" \
      --type=firestore-native \
      --project="${PROJECT_ID}" \
      --quiet
else
  echo "# Firestore (default) database already exists (skipping create)"
fi

# 9. Create Artifact Registry Docker repository and apply cleanup policy to stay inside 0.5 GB free tier
if ! gcloud artifacts repositories describe "${AR_REPO_NAME}" --location="${REGION}" --project="${PROJECT_ID}" --quiet >/dev/null 2>&1; then
  run_cmd "Create Artifact Registry Docker repository ${AR_REPO_NAME} in ${REGION}" \
    gcloud artifacts repositories create "${AR_REPO_NAME}" \
      --repository-format=docker \
      --location="${REGION}" \
      --description="BrandGuard Live container images" \
      --project="${PROJECT_ID}" \
      --quiet
else
  echo "# Artifact Registry repository ${AR_REPO_NAME} already exists (skipping create)"
fi

run_cmd "Preview Artifact Registry cleanup policy (dry-run)" \
  gcloud artifacts repositories set-cleanup-policies "${AR_REPO_NAME}" \
    --location="${REGION}" \
    --project="${PROJECT_ID}" \
    --policy="${AR_POLICY_FILE}" \
    --dry-run \
    --quiet

run_cmd "Apply Artifact Registry cleanup policy (keep 3 most recent versions)" \
  gcloud artifacts repositories set-cleanup-policies "${AR_REPO_NAME}" \
    --location="${REGION}" \
    --project="${PROJECT_ID}" \
    --policy="${AR_POLICY_FILE}" \
    --quiet

# 10. Create Secret Manager secrets (5 total, inside 6 free versions/mo) & grant per-secret access
ensure_secret() {
  local secret_id="$1"
  local initial_value="$2"
  if ! gcloud secrets describe "${secret_id}" --project="${PROJECT_ID}" --quiet >/dev/null 2>&1; then
    run_cmd "Create Secret Manager secret ${secret_id}" \
      gcloud secrets create "${secret_id}" \
        --replication-policy=automatic \
        --project="${PROJECT_ID}" \
        --quiet
  else
    echo "# Secret ${secret_id} already exists (skipping create)"
  fi

  local existing_ver
  existing_ver="$(gcloud secrets versions list "${secret_id}" --project="${PROJECT_ID}" --limit=1 --format="value(name)" --quiet 2>/dev/null || true)"
  if [[ -z "${existing_ver}" ]]; then
    echo "# Adding initial version to secret ${secret_id}"
    printf '%s' "${initial_value}" | gcloud secrets versions add "${secret_id}" \
      --data-file=- \
      --project="${PROJECT_ID}" \
      --quiet >/dev/null
  else
    echo "# Secret ${secret_id} already has an active version (preserving existing value)"
  fi

  run_cmd "Grant secretAccessor to ${RUNTIME_SA_NAME} on secret ${secret_id}" \
    gcloud secrets add-iam-policy-binding "${secret_id}" \
      --member="serviceAccount:${RUNTIME_SA_EMAIL}" \
      --role="roles/secretmanager.secretAccessor" \
      --project="${PROJECT_ID}" \
      --quiet >/dev/null

  if [[ "${PROJECT_IAM_BLOCKED}" == "true" ]]; then
    run_cmd "Grant secretAccessor to lab fallback SA on secret ${secret_id}" \
      gcloud secrets add-iam-policy-binding "${secret_id}" \
        --member="serviceAccount:${FALLBACK_COMPUTE_SA}" \
        --role="roles/secretmanager.secretAccessor" \
        --project="${PROJECT_ID}" \
        --quiet >/dev/null
  fi
}

GENERATED_WORKSPACE_KEY="$("${CLOUDSDK_PYTHON:-python3}" -c 'import secrets; print(secrets.token_urlsafe(24))' 2>/dev/null || openssl rand -hex 24)"
ensure_secret "brandguard-workspace-key" "${GENERATED_WORKSPACE_KEY}"
ensure_secret "brandguard-slack-signing-secret" "UNCONFIGURED"
ensure_secret "brandguard-slack-bot-token" "UNCONFIGURED"
ensure_secret "brandguard-teams-webhook-secret" "UNCONFIGURED"
ensure_secret "brandguard-whatsapp-secret" "UNCONFIGURED"

# 11. Create Cloud Monitoring email notification channel & $5 monthly billing budget (non-fatal in lab sandbox)
BILLING_CURRENCY="$(gcloud billing accounts describe "${BILLING_ACCOUNT_ID}" --format="value(currencyCode)" --quiet 2>/dev/null || echo "USD")"
if [[ -z "${BUDGET_AMOUNT:-}" ]]; then
  if [[ "${BILLING_CURRENCY}" == "INR" ]]; then
    BUDGET_AMOUNT="425.00INR"
  else
    BUDGET_AMOUNT="${BUDGET_USD}${BILLING_CURRENCY}"
  fi
fi

CHANNEL_NAME=""
ACCESS_TOKEN="$(gcloud auth print-access-token --quiet)"
if [[ -n "${ACCESS_TOKEN}" ]]; then
  echo ""
  echo "# Check or create Cloud Monitoring email notification channel for ${ALERT_EMAIL}"
  EXISTING_CHANNELS_JSON="$(curl -fsS -H "Authorization: Bearer ${ACCESS_TOKEN}" \
    "https://monitoring.googleapis.com/v3/projects/${PROJECT_ID}/notificationChannels?filter=type%3D%22email%22" 2>/dev/null || echo "{}")"
  CHANNEL_NAME="$(printf '%s' "${EXISTING_CHANNELS_JSON}" | "${CLOUDSDK_PYTHON:-python3}" -c '
import json, sys
email = sys.argv[1]
data = json.load(sys.stdin)
for ch in data.get("notificationChannels", []):
    if ch.get("labels", {}).get("email_address") == email:
        print(ch.get("name", ""))
        break
' "${ALERT_EMAIL}" 2>/dev/null || true)"

  if [[ -z "${CHANNEL_NAME}" ]]; then
    CREATED_CH_JSON="$(curl -fsS -X POST \
      -H "Authorization: Bearer ${ACCESS_TOKEN}" \
      -H "Content-Type: application/json" \
      -d "{\"type\":\"email\",\"displayName\":\"BrandGuard Budget & Ops Alerts\",\"labels\":{\"email_address\":\"${ALERT_EMAIL}\"}}" \
      "https://monitoring.googleapis.com/v3/projects/${PROJECT_ID}/notificationChannels" 2>/dev/null || echo "{}")"
    CHANNEL_NAME="$(printf '%s' "${CREATED_CH_JSON}" | "${CLOUDSDK_PYTHON:-python3}" -c 'import json,sys; print(json.load(sys.stdin).get("name",""))' 2>/dev/null || true)"
  fi
  if [[ -n "${CHANNEL_NAME}" ]]; then
    echo "# Monitoring email channel ready: ${CHANNEL_NAME}"
  fi
fi

echo ""
echo "# Checking monthly billing budget on billing account ${BILLING_ACCOUNT_ID}"
if EXISTING_BUDGET="$(gcloud billing budgets list --billing-account="${BILLING_ACCOUNT_ID}" \
  --filter="displayName=\"${BUDGET_DISPLAY_NAME}\"" --format="value(name)" --quiet 2>/dev/null)"; then
  if [[ -z "${EXISTING_BUDGET}" ]]; then
    BUDGET_ARGS=(
      --billing-account="${BILLING_ACCOUNT_ID}"
      --display-name="${BUDGET_DISPLAY_NAME}"
      --budget-amount="${BUDGET_AMOUNT}"
      --calendar-period=month
      --filter-projects="projects/${PROJECT_ID}"
      --threshold-rule=percent=0.50,basis=current-spend
      --threshold-rule=percent=0.90,basis=current-spend
      --threshold-rule=percent=1.00,basis=current-spend
      --quiet
    )
    if [[ -n "${CHANNEL_NAME}" ]]; then
      BUDGET_ARGS+=(--notifications-rule-monitoring-notification-channels="${CHANNEL_NAME}")
    fi
    run_cmd "Create monthly billing budget alert (50%, 90%, 100% thresholds) for project ${PROJECT_ID}" \
      gcloud billing budgets create "${BUDGET_ARGS[@]}"
  else
    echo "# Billing budget '${BUDGET_DISPLAY_NAME}' already exists (${EXISTING_BUDGET})"
  fi
else
  echo "[WARN] Billing budget creation skipped: ${ACTIVE_ACCOUNT} lacks billing account permissions on ${BILLING_ACCOUNT_ID} (managed externally by lab sandbox)."
fi

echo ""
echo "============================================================"
echo " Bootstrap complete for ${PROJECT_ID} (${REGION})!"
echo " Effective Cloud Run SA: ${EFFECTIVE_RUNTIME_SA}"
echo " Custom Runtime SA:      ${RUNTIME_SA_EMAIL}"
echo " Builder SA:             ${BUILDER_SA_EMAIL}"
echo " GCS Bucket:             gs://${BUCKET_NAME}"
echo " Firestore DB:           (default) [${REGION}]"
echo " AR Repo:                ${REGION}-docker.pkg.dev/${PROJECT_ID}/${AR_REPO_NAME}"
echo " Monitoring Channel:     ${CHANNEL_NAME:-skipped}"
echo "============================================================"
