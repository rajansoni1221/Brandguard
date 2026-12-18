# BrandGuard Live

> Autonomous AI Creative Quality Assurance (QA) proofing service that audits static artworks and video reels against client brand guidelines and draws numbered visual redlines directly onto proofs with actionable `FIX` / `WARN` checklists.

## Architecture Overview

BrandGuard Live is a **single-container Python + FastAPI web app & API** deployed on **Cloud Run** (`asia-south1`, scale-to-zero), combining:
- **Deterministic Computer Vision (Pillow + OpenCV)**: Keyframe extraction, edge safe-zone geometry checks, WCAG contrast ratio calculation, dominant hex color extraction, and crisp numbered dashed redline rendering (`1, 2, 3...`) onto non-destructive raster proof copies.
- **Multimodal AI Auditing (`google-genai` via Vertex AI / Gemini Enterprise Agent Platform)**: Brand PDF rule extraction and structured visual/copy defect detection with normalized `[ymin, xmin, ymax, xmax]` (0–1000) bounding boxes using `gemini-3.5-flash-lite` (default) and `gemini-4-hydrogen` (optional high-reasoning mode).
- **Persistence (`asia-south1`)**: Cloud Firestore (Native mode) for Brand Profiles and Audit Reports; Cloud Storage (7-day lifecycle expiry on raw uploads and redlined proofs) for binary assets.
- **Integrations**: Single-page Web Proofing UI, Slack Events webhook, Microsoft Teams Bot webhook, and WhatsApp webhook, backed by Secret Manager.

## Project Status

- [x] **Phase 1 — Design**: Requirements restated, architecture, data model, endpoints, and `< $5/mo` cost estimate complete.
- [x] **Phase 2 — Bootstrap Infra**: Idempotent [infra/setup.sh](file:///Users/rajan.kumar/.gemini/antigravity/scratch/brandguard-live/infra/setup.sh) executed against `geminisprint26del-4656` (`asia-south1`).
- [x] **Phase 3 — Build Locally**: FastAPI app, OpenCV/Pillow CV + redline engine, Vertex AI Gemini multimodal auditor, Web Proofing UI, Slack/Teams/WhatsApp webhooks, sample data, and `Dockerfile`.
- [x] **Phase 4 — Test**: 9 automated `pytest` tests + 16-case QA & prompt-injection eval suite passing (`100%`).
- [x] **Phase 5 — Deploy**: Deployed `brandguard-live:v3` (`brandguard-live-00003-zcx`) to Cloud Run in `asia-south1` and verified live Vertex AI + GCS + Firestore end-to-end.
- [x] **Phase 6 — Operate**: Added [cloudbuild.yaml](file:///Users/rajan.kumar/.gemini/antigravity/scratch/brandguard-live/cloudbuild.yaml), [infra/alert-policy.json](file:///Users/rajan.kumar/.gemini/antigravity/scratch/brandguard-live/infra/alert-policy.json) (live 5xx Monitoring alert), and [infra/teardown.sh](file:///Users/rajan.kumar/.gemini/antigravity/scratch/brandguard-live/infra/teardown.sh).

## GCP Bootstrap (Phase 2)

Target project: `geminisprint26del-4656` (`asia-south1`, Billing Account `019339-F397EE-C0779D`).

1. Open a fresh shell (or source `~/.zshrc`) and authenticate with `devstar4656@gcplab.me`:
   ```bash
   source ~/.zshrc
   gcloud auth login
   gcloud auth application-default login
   ```
2. Run the idempotent bootstrap script:
   ```bash
   cd /Users/rajan.kumar/.gemini/antigravity/scratch/brandguard-live
   ./infra/setup.sh
   ```
   This sets project/region, enables required APIs, creates `brandguard-runtime` and `brandguard-builder` service accounts with least-privilege IAM, creates GCS bucket `gs://geminisprint26del-4656-brandguard-assets` (7-day prefix TTL), Firestore `(default)` Native DB, Artifact Registry repo `brandguard-live` (keep-3 cleanup policy), Secret Manager secrets, and the `$5.00` monthly budget alert (50%/90%/100%) to `devstar4656@gcplab.me`.

## Local Setup & Walkthrough (Phase 3)

### 1. Run Locally (Offline Mock or Live Vertex AI + GCS/Firestore)
```bash
cd /Users/rajan.kumar/.gemini/antigravity/scratch/brandguard-live

# Option A — Pure local / zero-cost offline mode:
BRANDGUARD_STORAGE_BACKEND=local BRANDGUARD_AI_MODE=mock BRANDGUARD_USE_SECRET_MANAGER=false \
  .venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8080

# Option B — Local server connected to real Vertex AI Gemini + GCS + Firestore (uses ADC):
GOOGLE_CLOUD_PROJECT=geminisprint26del-4656 GOOGLE_CLOUD_LOCATION=global \
  BRANDGUARD_STORAGE_BACKEND=gcp BRANDGUARD_AI_MODE=vertex BRANDGUARD_USE_SECRET_MANAGER=false \
  .venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8080
```
Open `http://127.0.0.1:8080` in your browser (Workspace Key defaults to `dev-local-key` locally).

### 2. Main User Flows
1. **Brand Guidelines Tab:** Upload [sample_data/sample_brand_guideline.pdf](file:///Users/rajan.kumar/.gemini/antigravity/scratch/brandguard-live/sample_data/sample_brand_guideline.pdf) or use the seeded **Apex Nova Beverage** profile.
2. **Creative Proofing Tab:** Click **Demo: Defective Post**, **Demo: Compliant Post**, or **Demo: Defective Video Reel** (or drag-and-drop your own PNG/JPG/MP4) to see numbered red/amber `FIX`/`WARN` boxes and green `✓ PASS` boxes paired with the fix checklist.
3. **Chat Simulator Tab:** Pick **Slack**, **Microsoft Teams**, or **WhatsApp** and click **Simulate @BrandGuard Mention** to inspect the formatted thread reply and annotated proof image.

## Tests & Evaluation (Phase 4)

```bash
cd /Users/rajan.kumar/.gemini/antigravity/scratch/brandguard-live
PYTHONPATH=. .venv/bin/pytest -v tests/test_brandguard.py
PYTHONPATH=. .venv/bin/python tests/eval_brandguard.py
```

## Operations & CI/CD (Phase 6)

- **CI/CD Pipeline:** [cloudbuild.yaml](file:///Users/rajan.kumar/.gemini/antigravity/scratch/brandguard-live/cloudbuild.yaml) runs `pytest` + `eval_brandguard.py`, builds/pushes to Artifact Registry, and deploys to Cloud Run.
- **Monitoring Alert Policy:** [infra/alert-policy.json](file:///Users/rajan.kumar/.gemini/antigravity/scratch/brandguard-live/infra/alert-policy.json) (`BrandGuard Live — Cloud Run 5xx Error Alert` linked to `devstar4656@gcplab.me`).
- **Teardown:** Run `./infra/teardown.sh` when finished with the project to remove Cloud Run, Monitoring alerts, Artifact Registry, Cloud Storage, Secret Manager secrets, and custom service accounts.

## Deployment (Phase 5)

- **Service:** `brandguard-live` (`asia-south1`, project `geminisprint26del-4656`)
- **Public Web UI URL:** `https://brandguard-live-nfc4tcrgsa-el.a.run.app`
- **Live Webhook Endpoints:**
  - Slack: `https://brandguard-live-nfc4tcrgsa-el.a.run.app/webhooks/slack`
  - MS Teams: `https://brandguard-live-nfc4tcrgsa-el.a.run.app/webhooks/teams`
  - WhatsApp: `https://brandguard-live-nfc4tcrgsa-el.a.run.app/webhooks/whatsapp`

```bash
# Build & deploy commands
gcloud builds submit . \
  --tag=asia-south1-docker.pkg.dev/geminisprint26del-4656/brandguard-live/brandguard-live:v2 \
  --project=geminisprint26del-4656 --quiet

gcloud run deploy brandguard-live \
  --image=asia-south1-docker.pkg.dev/geminisprint26del-4656/brandguard-live/brandguard-live:v2 \
  --region=asia-south1 --project=geminisprint26del-4656 \
  --service-account=228308348705-compute@developer.gserviceaccount.com \
  --no-invoker-iam-check --min-instances=0 --max-instances=2 \
  --cpu=1 --memory=1Gi --concurrency=20 --timeout=120s \
  --set-env-vars=GOOGLE_CLOUD_PROJECT=geminisprint26del-4656,GOOGLE_CLOUD_LOCATION=global,GCP_REGION=asia-south1,BRANDGUARD_STORAGE_BACKEND=gcp,BRANDGUARD_AI_MODE=vertex,BRANDGUARD_USE_SECRET_MANAGER=true,BRANDGUARD_GCS_BUCKET_NAME=geminisprint26del-4656-brandguard-assets \
  --quiet
```
