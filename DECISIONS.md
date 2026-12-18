# Architecture & Engineering Decisions (DECISIONS.md)

## ADR-001: Web App + API with Gemini Multimodal Features (vs. ADK Agent Runtime)
- **Date**: 2026-12-18 (Phase 1)
- **Decision**: Build BrandGuard Live as a stateless FastAPI application on Cloud Run with structured `google-genai` calls and deterministic OpenCV/Pillow computer vision, rather than deploying an autonomous ADK multi-step agent loop.
- **Trade-offs**:
  - *Pros*: Predictable <15s latency per static creative, zero agent-loop token amplification (critical for the $5/month hard cap), single Cloud Run service with scale-to-zero ($0 idle cost), strict JSON schema guarantees for bounding boxes.
  - *Cons*: Less flexible for open-ended multi-turn conversational tool use; if conversational creative Q&A is added later, individual audit functions can be exposed as ADK tools.

## ADR-002: Hybrid Deterministic CV + Gemini Multimodal Pipeline
- **Date**: 2026-12-18 (Phase 1)
- **Decision**: Combine deterministic OpenCV/Pillow checks (hex palette Euclidean/Delta-E distance, edge/UI safe-zone geometry, WCAG contrast sampling, keyframe extraction) with Gemini multimodal defect detection (`gemini-3.5-flash-lite` default).
- **Trade-offs**:
  - *Pros*: Prevents LLM hallucinations on math/geometry (exact pixel margins, hex distances, contrast ratios) and cuts video token costs by >90% by extracting 8–16 representative keyframes rather than uploading raw multi-megabyte video streams.
  - *Cons*: Flattened raster images cannot expose original font file metadata (PSD/AI layers); font checks remain visual/heuristic unless source metadata is provided.

## ADR-003: Single-Region Data (`asia-south1`) + Gemini Endpoint Strategy
- **Date**: 2026-12-18 (Phase 1)
- **Decision**: Host Cloud Run, Firestore (Native), Cloud Storage, and Artifact Registry in `asia-south1` (Mumbai). Route Vertex AI `google-genai` inference to `asia-south1` if available at probe time, or `global` if the target Flash model is not yet served regionally in Mumbai.
- **Trade-offs**:
  - *Pros*: Minimizes user-facing upload/UI latency in India and keeps all stored brand assets in `asia-south1`, while avoiding 404 model availability errors on Vertex AI.
  - *Cons*: If `global` is required for a newer Gemini model, inference traffic traverses Google's global routing rather than staying strictly inside `asia-south1`.

## ADR-004: 7-Day Cloud Storage Lifecycle Expiry for Assets & Proofs
- **Date**: 2026-12-18 (Phase 1)
- **Decision**: Automatically delete uploaded raw creatives and generated redline proofs from Cloud Storage after 7 days, while keeping structured audit metadata and Brand Profiles in Firestore.
- **Trade-offs**:
  - *Pros*: Keeps Cloud Storage usage well below 5 GB/month (<$0.15/month in `asia-south1`) and reduces long-term client asset exposure.
  - *Cons*: Designers must download proofs or re-run audits after 7 days.

## ADR-005: Dedicated Runtime & Builder Service Accounts + Resource-Scoped IAM
- **Date**: 2026-12-18 (Phase 2)
- **Decision**: Create two separate service accounts—`brandguard-runtime` (Cloud Run execution) and `brandguard-builder` (Cloud Build / CI/CD)—and scope Secret Manager (`secretAccessor`) per secret and Cloud Storage (`objectUser`) to the single BrandGuard bucket instead of granting project-wide storage/secret roles.
- **Trade-offs**:
  - *Pros*: Enforces least privilege, avoids the default Compute Engine SA, and limits blast radius if a runtime credential or build step is compromised.
  - *Cons*: Slightly more setup commands in `infra/setup.sh`.

## ADR-006: Cloud Monitoring Email Channel via REST API v3 (No `beta` Component Required)
- **Date**: 2026-12-18 (Phase 2)
- **Decision**: Create the Cloud Monitoring email notification channel in `infra/setup.sh` via the Monitoring v3 REST API (`curl` with `gcloud auth print-access-token`) rather than `gcloud beta monitoring channels create`.
- **Trade-offs**:
  - *Pros*: Works cleanly on a fresh `gcloud` install without requiring `gcloud components install beta`, while still linking `devstar4656@gcplab.me` to the `$5.00` billing budget alerts.
  - *Cons*: Requires `curl` + `python3` for JSON parsing in the bootstrap script.

## ADR-007: WhatsApp Webhook + "What's Wrong & What's Right" Proof Annotations
- **Date**: 2026-12-18 (Phase 2 addendum)
- **Decision**: Expand chat integrations to include **WhatsApp** (Meta WhatsApp Cloud API / Twilio webhook + UI simulator) alongside Slack and Microsoft Teams, and render both **red/amber `FIX`/`WARN` boxes** (what is wrong and how to fix it) and **green `PASS` callouts** (what is right, e.g., logo legibility/brand colors) on annotated screenshots and video frames.
- **Trade-offs**:
  - *Pros*: Gives designers and video editors clear, balanced visual feedback on every asset and supports the three messaging channels agencies actually use.
  - *Cons*: Adds one more webhook adapter and optional Secret Manager token (still within the 6 free secret versions/month tier).

## ADR-008: Lab Sandbox Compute SA Fallback (User-Approved)
- **Date**: 2026-12-18 (Phase 2 execution)
- **Decision**: Because the `@gcplab.me` user (`devstar4656@gcplab.me`) lacks `resourcemanager.projects.setIamPolicy` and Billing Account Admin permissions, `infra/setup.sh` logs `[WARN]` on those lab-restricted steps and grants resource-level GCS/Secret access to `228308348705-compute@developer.gserviceaccount.com` (in addition to `brandguard-runtime`) per explicit user approval.
- **Trade-offs**:
  - *Pros*: Unblocks end-to-end Vertex AI, Firestore, GCS, and Secret Manager execution immediately in the lab without waiting on an org/project IAM admin.
  - *Cons*: Uses the lab's pre-authorized compute SA (`roles/editor`) for Vertex AI and Firestore until a project IAM admin grants `roles/aiplatform.user` and `roles/datastore.user` to `brandguard-runtime`.

## ADR-009: Interior-Padded Otsu Contrast Sampling & Collision-Free Callout Pills
- **Date**: 2026-12-18 (Phase 4)
- **Decision**: Replaced percentile-based contrast sampling (which misread solid CTA buttons with <20% text coverage as `1.0:1`) with lower-threshold Canny (`22, 65`) + `9px` interior border padding + Otsu bimodal thresholding, and upgraded `render_proof_image` to place collision-free floating callout pills (`1 • Safe zone breach`, `✓ 4 • Contrast ok`) clamped inside image bounds.
- **Trade-offs**:
  - *Pros*: Eliminates false-positive `1.0:1` button warnings on compliant creatives while catching faint low-contrast text (`1.4:1`), and makes exported proof PNGs immediately self-explanatory in Slack/Teams/WhatsApp threads.
  - *Cons*: Crowded creatives with many adjacent defects may stack pills slightly away from exact corners to avoid overlap.

## ADR-010: Photo-Realism Exemption, Weighted Category Scoring & Single-Audit Proof Tokens
- **Date**: 2026-12-18 (Phase 5/6 hardening)
- **Decision**:
  1. Restrict deterministic CV hex-palette matching strictly to bounded ultra-uniform graphic/UI regions (`local_std < 3.0`, `grad_mag < 8.0`, `<= 42%` area, `<= 2` canvas borders), gate contrast strictly on `>= 4` glyph-sized connected components, and exempt full-bleed photographic horizons from edge safe-zone breaches.
  2. Add `PhotographyGuidelines` to `BrandProfile` / `ExtractedBrandRules` so Gemini evaluates real-world photography via art-direction rules (`photography` category) rather than strict hex matching.
  3. Replace `?key=<workspace_key>` query links with authenticated `fetch()` blobs in the UI and short-lived (15-minute), single-audit HMAC download tokens (`?token=...&exp=...`).
  4. Replace flat penalty math with weighted category scoring (`Brand 30%`, `Copy 20%`, `Visual/Photo 20%`, `Safe-Zone 15%`, `Logo 15%`), explicit approval statuses, aspect-ratio preset auto-detection (`auto`), and overlapping box deduplication.
- **Trade-offs**:
  - *Pros*: Eliminates false positives on real-life key visuals (`KV2.jpg`), protects the master Workspace Key from URLs/history, and keeps QA scores fair and actionable.
  - *Cons*: Proof download links shared in chat expire after 15 minutes (requiring re-fetch from `/api/audits/{audit_id}` if needed later).
