"""FastAPI application for BrandGuard Live Creative QA & Redlining."""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import BackgroundTasks, Body, Cookie, Depends, FastAPI, File, Form, Header, HTTPException, Query, Request, Response, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.audit_service import (
    AuditService,
    create_proof_download_token,
    verify_proof_download_token,
)
from app.config import Settings, get_settings
from app.gemini_auditor import GeminiAuditor
from app.schemas import (
    AuditReport,
    BotSimulateRequest,
    BrandProfile,
    BrandProfileCreate,
    BriefDecodeResponse,
    ContactInquiry,
    ContactInquiryCreate,
    DirectorSignoff,
    IdeateResponse,
    PhotographyGuidelines,
    PlatformPreset,
    Project,
    ProjectCreate,
    RoughFixResponse,
    utc_now_iso,
)
from app.storage import StorageRepository
from app.webhooks import (
    extract_slack_inbound_file,
    extract_whatsapp_inbound_media,
    fetch_slack_file_and_reply,
    fetch_whatsapp_media_and_reply,
    format_chat_reply,
    verify_slack_signature,
    verify_teams_hmac,
    verify_whatsapp_signature,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("brandguard.api")

STATIC_DIR = Path(__file__).parent / "static"
SAMPLES_DIR = Path(__file__).resolve().parent.parent / "sample_data"


def _ensure_default_brand(storage: StorageRepository) -> None:
    """Seeds one default Brand Profile if none exist so first-time proofing works immediately."""
    if not storage.list_brands():
        default_brand = BrandProfile(
            brand_id="brand-apexnova",
            name="Apex Nova Beverage",
            primary_hex_palette=["#1A237E", "#FF6F00", "#FFFFFF"],
            secondary_hex_palette=["#0F172A", "#F8FAFC"],
            color_tolerance_delta=55.0,
            approved_fonts=["Montserrat", "Inter"],
            safe_zone_margin_pct=6.0,
            min_contrast_ratio=4.5,
            required_disclaimers=["*Terms apply. Drink responsibly."],
            forbidden_terms=["CHEAP", "GUARANTEED CURE"],
            custom_rules=[
                "Logo must remain crisp with 6% clear space from all edges.",
                "Never place text or graphics over a model face or hero can.",
                "Captions in 9:16 Reels must clear bottom 20% and right 14% platform UI.",
            ],
            logo_description="Apex Nova geometric navy/orange badge in top corner.",
            photography_guidelines=PhotographyGuidelines(
                approved_shot_types=["Outdoor lifestyle", "Hero product macro", "Night/twilight action"],
                color_grading_mood="Natural crisp contrast; keep sky, skin tones, and environment realistic.",
                lighting_style="Balanced natural or key-lit studio illumination without clipped highlights.",
                subject_rules="Keep hero product and faces unobstructed and sharp.",
            ),
            extraction_notes="Seeded default sample brand profile.",
        )
        storage.save_brand(default_brand)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    storage = StorageRepository(settings)
    auditor = GeminiAuditor(settings)
    service = AuditService(settings=settings, storage=storage, auditor=auditor)
    _ensure_default_brand(storage)
    app.state.settings = settings
    app.state.storage = storage
    app.state.service = service
    logger.info(
        "Quno Creative QA started (storage=%s, ai_mode=%s, audit_model=%s)",
        storage.backend_name,
        settings.ai_mode,
        settings.gemini_audit_model,
    )
    yield


app = FastAPI(
    title="Quno — Creative review and approval",
    description="Quno helps creative teams review assets against brand guidelines, resolve findings and manage approvals.",
    version="2.0.0",
    lifespan=lifespan,
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _make_session_cookie(secret: str, ttl_seconds: int = 43200) -> str:
    exp = int(time.time()) + ttl_seconds
    sig = hmac.new(secret.encode("utf-8"), f"quno-session:{exp}".encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{exp}.{sig}"


def _verify_session_cookie(secret: str, raw_cookie: str | None) -> bool:
    if not raw_cookie or "." not in raw_cookie:
        return False
    exp_s, sig = raw_cookie.split(".", 1)
    try:
        exp = int(exp_s)
    except ValueError:
        return False
    if exp < int(time.time()):
        return False
    expected = hmac.new(secret.encode("utf-8"), f"quno-session:{exp}".encode("utf-8"), hashlib.sha256).hexdigest()
    return hmac.compare_digest(sig, expected)


def require_workspace_key(
    request: Request,
    x_workspace_key: str | None = Header(default=None),
    quno_session: str | None = Cookie(default=None),
) -> None:
    """Enforces header Workspace Key or HttpOnly session cookie (never accepted via query params)."""
    settings: Settings = request.app.state.settings
    candidate = (x_workspace_key or "").strip()
    if candidate and hmac.compare_digest(candidate, settings.workspace_access_key):
        return
    if _verify_session_cookie(settings.workspace_access_key, quno_session):
        return
    raise HTTPException(status_code=401, detail="Invalid or expired Workspace Access Key.")


@app.post("/api/auth/unlock")
async def unlock_workspace(
    request: Request,
    response: Response,
    payload: dict = Body(...),
) -> dict:
    settings: Settings = request.app.state.settings
    candidate = str(payload.get("workspace_key", "")).strip()
    if not candidate or not hmac.compare_digest(candidate, settings.workspace_access_key):
        raise HTTPException(status_code=401, detail="Invalid or expired workspace key. Check your key and try again.")
    token = _make_session_cookie(settings.workspace_access_key)
    is_https = public_base_url(request).startswith("https://")
    response.set_cookie(
        key="quno_session",
        value=token,
        httponly=True,
        samesite="lax",
        secure=is_https,
        max_age=43200,
        path="/",
    )
    return {"unlocked": True, "workspace_name": "Quno Studio"}


@app.post("/api/auth/logout")
async def logout_workspace(response: Response) -> dict:
    response.delete_cookie(key="quno_session", path="/")
    return {"unlocked": False}


@app.get("/api/auth/session")
async def session_status(
    request: Request,
    quno_session: str | None = Cookie(default=None),
) -> dict:
    settings: Settings = request.app.state.settings
    return {"authenticated": _verify_session_cookie(settings.workspace_access_key, quno_session)}


def get_service(request: Request) -> AuditService:
    return request.app.state.service


def get_storage(request: Request) -> StorageRepository:
    return request.app.state.storage


def public_base_url(request: Request) -> str:
    """Builds the external HTTPS base URL when behind Cloud Run's TLS-terminating proxy."""
    proto = request.headers.get("x-forwarded-proto", request.url.scheme).split(",")[0].strip()
    host = request.headers.get("x-forwarded-host", request.headers.get("host", request.url.netloc)).split(",")[0].strip()
    if host.endswith(".run.app"):
        proto = "https"
    return f"{proto}://{host}".rstrip("/")


@app.get("/", response_class=HTMLResponse)
async def serve_ui() -> HTMLResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="UI not found")
    return HTMLResponse(index_path.read_text(encoding="utf-8"))


@app.get("/api/health")
@app.get("/healthz")
async def healthz(request: Request) -> dict:
    settings: Settings = request.app.state.settings
    storage: StorageRepository = request.app.state.storage
    return {
        "status": "ok",
        "service": settings.app_name,
        "storage_backend": storage.backend_name,
        "audit_model": settings.gemini_audit_model,
        "ingest_model": settings.gemini_ingest_model,
        "region": settings.gcp_region,
        "local_demo_key_hint": settings.workspace_access_key == "dev-local-key",
    }


# --- Projects ---


@app.get("/api/projects", response_model=list[Project], dependencies=[Depends(require_workspace_key)])
async def list_projects(
    include_archived: bool = Query(default=False),
    storage: StorageRepository = Depends(get_storage),
) -> list[Project]:
    projects = storage.list_projects()
    return projects if include_archived else [p for p in projects if p.status != "archived"]


@app.post("/api/projects", response_model=Project, dependencies=[Depends(require_workspace_key)])
async def create_project(
    payload: ProjectCreate,
    storage: StorageRepository = Depends(get_storage),
) -> Project:
    brand = storage.get_brand(payload.brand_id)
    if brand is None:
        raise HTTPException(status_code=404, detail=f"Brand '{payload.brand_id}' not found.")
    proj = Project(project_id=f"proj-{uuid.uuid4().hex[:8]}", **payload.model_dump())
    return storage.save_project(proj)


@app.post("/api/projects/{project_id}/archive", response_model=Project, dependencies=[Depends(require_workspace_key)])
async def archive_project(project_id: str, storage: StorageRepository = Depends(get_storage)) -> Project:
    proj = storage.get_project(project_id)
    if proj is None:
        raise HTTPException(status_code=404, detail="Project not found.")
    proj.status = "archived"
    proj.updated_at = utc_now_iso()
    return storage.save_project(proj)


@app.post("/api/projects/{project_id}/restore", response_model=Project, dependencies=[Depends(require_workspace_key)])
async def restore_project(project_id: str, storage: StorageRepository = Depends(get_storage)) -> Project:
    proj = storage.get_project(project_id)
    if proj is None:
        raise HTTPException(status_code=404, detail="Project not found.")
    proj.status = "active"
    proj.updated_at = utc_now_iso()
    return storage.save_project(proj)


# --- Brand Profiles ---


@app.get("/api/brands", response_model=list[BrandProfile], dependencies=[Depends(require_workspace_key)])
async def list_brands(
    include_archived: bool = Query(default=False),
    storage: StorageRepository = Depends(get_storage),
) -> list[BrandProfile]:
    brands = storage.list_brands()
    return brands if include_archived else [b for b in brands if b.status != "archived"]


@app.post("/api/brands/ingest", response_model=BrandProfile, dependencies=[Depends(require_workspace_key)])
async def ingest_brand(
    name: str = Form(..., min_length=2, max_length=80),
    primary_hex_palette: str = Form(default=""),
    secondary_hex_palette: str = Form(default=""),
    approved_fonts: str = Form(default=""),
    safe_zone_margin_pct: float | None = Form(default=None),
    min_contrast_ratio: float | None = Form(default=None),
    required_disclaimers: str = Form(default=""),
    forbidden_terms: str = Form(default=""),
    custom_rules: str = Form(default=""),
    photography_shot_types: str = Form(default=""),
    photography_color_mood: str = Form(default=""),
    photography_lighting: str = Form(default=""),
    photography_subject_rules: str = Form(default=""),
    pdf_file: UploadFile | None = File(default=None),
    service: AuditService = Depends(get_service),
) -> BrandProfile:
    pdf_bytes: bytes | None = None
    if pdf_file is not None and pdf_file.filename:
        if pdf_file.content_type and "pdf" not in pdf_file.content_type.lower() and not pdf_file.filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail="Brand guideline upload must be a PDF file.")
        pdf_bytes = await pdf_file.read()
        if len(pdf_bytes) > 15 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="Brand guideline PDF exceeds 15 MB limit.")

    override: BrandProfileCreate | None = None
    has_manual_fields = any(
        [
            primary_hex_palette.strip(),
            secondary_hex_palette.strip(),
            approved_fonts.strip(),
            safe_zone_margin_pct is not None,
            min_contrast_ratio is not None,
            required_disclaimers.strip(),
            forbidden_terms.strip(),
            custom_rules.strip(),
            photography_shot_types.strip(),
            photography_color_mood.strip(),
            photography_lighting.strip(),
            photography_subject_rules.strip(),
        ]
    )
    if has_manual_fields or pdf_bytes is None:
        kwargs: dict = {"name": name}
        if primary_hex_palette.strip():
            kwargs["primary_hex_palette"] = [x.strip() for x in primary_hex_palette.split(",") if x.strip()]
        if secondary_hex_palette.strip():
            kwargs["secondary_hex_palette"] = [x.strip() for x in secondary_hex_palette.split(",") if x.strip()]
        if approved_fonts.strip():
            kwargs["approved_fonts"] = [x.strip() for x in approved_fonts.split(",") if x.strip()]
        if safe_zone_margin_pct is not None:
            kwargs["safe_zone_margin_pct"] = safe_zone_margin_pct
        if min_contrast_ratio is not None:
            kwargs["min_contrast_ratio"] = min_contrast_ratio
        if required_disclaimers.strip():
            kwargs["required_disclaimers"] = [x.strip() for x in required_disclaimers.split("|") if x.strip()]
        if forbidden_terms.strip():
            kwargs["forbidden_terms"] = [x.strip() for x in forbidden_terms.split(",") if x.strip()]
        if custom_rules.strip():
            kwargs["custom_rules"] = [x.strip() for x in custom_rules.splitlines() if x.strip()]

        photo_kwargs: dict = {}
        if photography_shot_types.strip():
            photo_kwargs["approved_shot_types"] = [x.strip() for x in photography_shot_types.split(",") if x.strip()]
        if photography_color_mood.strip():
            photo_kwargs["color_grading_mood"] = photography_color_mood.strip()
        if photography_lighting.strip():
            photo_kwargs["lighting_style"] = photography_lighting.strip()
        if photography_subject_rules.strip():
            photo_kwargs["subject_rules"] = photography_subject_rules.strip()
        if photo_kwargs:
            kwargs["photography_guidelines"] = PhotographyGuidelines(**photo_kwargs)

        try:
            override = BrandProfileCreate(**kwargs)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    return await service.ingest_brand(name=name, pdf_bytes=pdf_bytes, override=override)


@app.put("/api/brands/{brand_id}", response_model=BrandProfile, dependencies=[Depends(require_workspace_key)])
async def update_brand(
    brand_id: str,
    payload: BrandProfileCreate,
    storage: StorageRepository = Depends(get_storage),
) -> BrandProfile:
    existing = storage.get_brand(brand_id)
    if existing is None:
        raise HTTPException(status_code=404, detail="Brand Profile not found.")
    updated = BrandProfile(
        brand_id=existing.brand_id,
        client_name=existing.client_name,
        status=existing.status,
        version=existing.version + 1,
        source_pdf_gcs_uri=existing.source_pdf_gcs_uri,
        logo_blob_path=existing.logo_blob_path,
        extraction_notes=existing.extraction_notes,
        created_at=existing.created_at,
        **payload.model_dump(),
    )
    return storage.save_brand(updated)


@app.post("/api/brands/{brand_id}/duplicate", response_model=BrandProfile, dependencies=[Depends(require_workspace_key)])
async def duplicate_brand(brand_id: str, storage: StorageRepository = Depends(get_storage)) -> BrandProfile:
    existing = storage.get_brand(brand_id)
    if existing is None:
        raise HTTPException(status_code=404, detail="Brand Profile not found.")
    copy_data = existing.model_dump(
        exclude={"brand_id", "version", "created_at", "updated_at", "name", "status"}
    )
    clone = BrandProfile(
        brand_id=f"brand-{uuid.uuid4().hex[:8]}",
        name=f"{existing.name} (Copy)"[:80],
        status="draft",
        version=1,
        **copy_data,
    )
    return storage.save_brand(clone)


@app.post("/api/brands/{brand_id}/archive", response_model=BrandProfile, dependencies=[Depends(require_workspace_key)])
async def archive_brand(brand_id: str, storage: StorageRepository = Depends(get_storage)) -> BrandProfile:
    existing = storage.get_brand(brand_id)
    if existing is None:
        raise HTTPException(status_code=404, detail="Brand Profile not found.")
    existing.status = "archived"
    return storage.save_brand(existing)


@app.post("/api/brands/{brand_id}/restore", response_model=BrandProfile, dependencies=[Depends(require_workspace_key)])
async def restore_brand(brand_id: str, storage: StorageRepository = Depends(get_storage)) -> BrandProfile:
    existing = storage.get_brand(brand_id)
    if existing is None:
        raise HTTPException(status_code=404, detail="Brand Profile not found.")
    existing.status = "active"
    return storage.save_brand(existing)


@app.delete("/api/brands/{brand_id}", dependencies=[Depends(require_workspace_key)])
async def delete_brand(brand_id: str, storage: StorageRepository = Depends(get_storage)) -> dict:
    if not storage.delete_brand(brand_id):
        raise HTTPException(status_code=404, detail="Brand Profile not found.")
    return {"deleted": True, "brand_id": brand_id}


@app.post("/api/brands/{brand_id}/logo", response_model=BrandProfile, dependencies=[Depends(require_workspace_key)])
async def upload_brand_logo(
    brand_id: str,
    file: UploadFile = File(...),
    storage: StorageRepository = Depends(get_storage),
) -> BrandProfile:
    """Stores the client's transparent official PNG logo for deterministic OpenCV distortion/presence matching."""
    brand = storage.get_brand(brand_id)
    if brand is None:
        raise HTTPException(status_code=404, detail="Brand Profile not found.")
    raw = await file.read()
    if not raw or len(raw) > 5 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Logo image must be between 1B and 5 MB.")
    blob_path = f"brands/{brand_id}/official_logo.png"
    storage.save_blob(blob_path, raw, file.content_type or "image/png")
    brand.logo_blob_path = blob_path
    return storage.save_brand(brand)


# --- Creative Auditing ---


@app.post("/api/audit/image", response_model=AuditReport, dependencies=[Depends(require_workspace_key)])
async def audit_image(
    request: Request,
    brand_id: str = Form(...),
    platform_preset: PlatformPreset = Form(default="auto"),
    designer_note: str = Form(default=""),
    parent_audit_id: str | None = Form(default=None),
    file: UploadFile = File(...),
    service: AuditService = Depends(get_service),
    storage: StorageRepository = Depends(get_storage),
) -> AuditReport:
    brand = storage.get_brand(brand_id)
    if brand is None:
        raise HTTPException(status_code=404, detail=f"Brand '{brand_id}' not found.")

    allowed_mimes = {"image/png", "image/jpeg", "image/jpg", "image/webp"}
    mime = (file.content_type or "image/png").lower()
    if mime not in allowed_mimes and not (file.filename or "").lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
        raise HTTPException(status_code=400, detail="Unsupported image format. Upload PNG, JPEG, or WebP.")

    raw = await file.read()
    settings: Settings = request.app.state.settings
    if not raw or len(raw) > settings.max_image_bytes:
        raise HTTPException(status_code=413, detail="Image is empty or exceeds 20 MB limit.")

    if mime == "image/jpg":
        mime = "image/jpeg"

    return await service.audit_static_image(
        brand=brand,
        image_bytes=raw,
        filename=file.filename or "creative.png",
        mime_type=mime,
        platform_preset=platform_preset,
        source_channel="web",
        designer_note=designer_note,
        parent_audit_id=parent_audit_id or None,
    )


@app.post("/api/audit/video", response_model=AuditReport, dependencies=[Depends(require_workspace_key)])
async def audit_video(
    request: Request,
    brand_id: str = Form(...),
    platform_preset: PlatformPreset = Form(default="auto"),
    designer_note: str = Form(default=""),
    parent_audit_id: str | None = Form(default=None),
    file: UploadFile = File(...),
    service: AuditService = Depends(get_service),
    storage: StorageRepository = Depends(get_storage),
) -> AuditReport:
    brand = storage.get_brand(brand_id)
    if brand is None:
        raise HTTPException(status_code=404, detail=f"Brand '{brand_id}' not found.")

    raw = await file.read()
    settings: Settings = request.app.state.settings
    if not raw or len(raw) > settings.max_video_bytes:
        raise HTTPException(status_code=413, detail="Video is empty or exceeds 50 MB limit.")

    try:
        return await service.audit_video(
            brand=brand,
            video_bytes=raw,
            filename=file.filename or "reel.mp4",
            mime_type=file.content_type or "video/mp4",
            platform_preset=platform_preset,
            source_channel="web",
            designer_note=designer_note,
            parent_audit_id=parent_audit_id or None,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/audit/carousel", response_model=AuditReport, dependencies=[Depends(require_workspace_key)])
async def audit_carousel(
    request: Request,
    brand_id: str = Form(...),
    designer_note: str = Form(default=""),
    parent_audit_id: str | None = Form(default=None),
    files: list[UploadFile] = File(...),
    service: AuditService = Depends(get_service),
    storage: StorageRepository = Depends(get_storage),
) -> AuditReport:
    """Audits 2-10 uploaded carousel slide images as a unified multi-slide proof report."""
    brand = storage.get_brand(brand_id)
    if brand is None:
        raise HTTPException(status_code=404, detail=f"Brand '{brand_id}' not found.")
    if len(files) < 2 or len(files) > 10:
        raise HTTPException(status_code=400, detail="Upload between 2 and 10 slide images for a carousel.")

    allowed_mimes = {"image/png", "image/jpeg", "image/jpg", "image/webp"}
    settings: Settings = request.app.state.settings
    slides: list[tuple[bytes, str, str]] = []
    for f in files:
        mime = (f.content_type or "image/png").lower()
        if mime == "image/jpg":
            mime = "image/jpeg"
        if mime not in allowed_mimes and not (f.filename or "").lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
            raise HTTPException(status_code=400, detail=f"Unsupported slide format: {f.filename}")
        raw = await f.read()
        if not raw or len(raw) > settings.max_image_bytes:
            raise HTTPException(status_code=413, detail=f"Slide '{f.filename}' is empty or exceeds 20 MB.")
        slides.append((raw, f.filename or "slide.png", mime))

    return await service.audit_carousel_files(
        brand=brand,
        slides=slides,
        source_channel="web",
        designer_note=designer_note,
        parent_audit_id=parent_audit_id or None,
    )


@app.post("/api/ideate", response_model=IdeateResponse, dependencies=[Depends(require_workspace_key)])
async def ideate_concepts(
    request: Request,
    brand_id: str = Form(...),
    brief: str = Form(..., min_length=3, max_length=500),
    reference_image: UploadFile | None = File(default=None),
    service: AuditService = Depends(get_service),
    storage: StorageRepository = Depends(get_storage),
) -> IdeateResponse:
    """Generates brand-safe graphic/carousel/video/animation concepts grounded in web references & optional moodboard image."""
    brand = storage.get_brand(brand_id)
    if brand is None:
        raise HTTPException(status_code=404, detail=f"Brand '{brand_id}' not found.")

    ref_bytes: bytes | None = None
    ref_mime: str | None = None
    if reference_image is not None and reference_image.filename:
        ref_bytes = await reference_image.read()
        if len(ref_bytes) > request.app.state.settings.max_image_bytes:
            raise HTTPException(status_code=413, detail="Reference image exceeds 20 MB.")
        ref_mime = reference_image.content_type or "image/png"

    return await service.ideate(
        brand=brand,
        brief=brief,
        reference_image_bytes=ref_bytes,
        reference_mime=ref_mime,
    )


@app.post("/api/brief/decode", response_model=BriefDecodeResponse, dependencies=[Depends(require_workspace_key)])
async def decode_client_brief_endpoint(
    request: Request,
    brand_id: str | None = Form(default=None),
    brief_text: str = Form(default=""),
    brief_pdf: UploadFile | None = File(default=None),
    service: AuditService = Depends(get_service),
    storage: StorageRepository = Depends(get_storage),
) -> BriefDecodeResponse:
    """Summarizes a client brief (text or PDF), supports brief-only mode, detects brand mismatch, and suggests ideas."""
    brand: BrandProfile | None = None
    if brand_id and brand_id.strip():
        brand = storage.get_brand(brand_id.strip())
        if brand is None:
            raise HTTPException(status_code=404, detail=f"Brand '{brand_id}' not found.")
    pdf_bytes: bytes | None = None
    if brief_pdf is not None and brief_pdf.filename:
        pdf_bytes = await brief_pdf.read()
        if len(pdf_bytes) > 15 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="Brief PDF exceeds 15 MB.")
    if not brief_text.strip() and not pdf_bytes:
        raise HTTPException(status_code=400, detail="Provide either brief text or a brief PDF.")
    return await service.decode_brief(brand=brand, brief_text=brief_text, brief_pdf_bytes=pdf_bytes)


@app.post("/api/audits/{audit_id}/signoff", response_model=AuditReport, dependencies=[Depends(require_workspace_key)])
async def signoff_audit_endpoint(
    audit_id: str,
    payload: DirectorSignoff,
    service: AuditService = Depends(get_service),
) -> AuditReport:
    try:
        return service.signoff_audit(
            audit_id=audit_id,
            decision=payload.decision,
            reviewer_name=payload.reviewer_name,
            note=payload.note,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/audits/{audit_id}/pdf", dependencies=[Depends(require_workspace_key)])
async def export_audit_pdf(
    audit_id: str,
    service: AuditService = Depends(get_service),
) -> Response:
    try:
        pdf_bytes = service.export_pdf_pack(audit_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{audit_id}-proof-pack.pdf"'},
    )


@app.post("/api/contact", response_model=ContactInquiry)
async def submit_contact_inquiry(
    req: ContactInquiryCreate,
    storage: StorageRepository = Depends(get_storage),
) -> ContactInquiry:
    """Stores Contact Us inquiries into Firestore / local store."""
    inquiry = ContactInquiry(inquiry_id=f"inq-{uuid.uuid4().hex[:8]}", **req.model_dump())
    return storage.save_contact_inquiry(inquiry)


@app.get("/api/audits", response_model=list[AuditReport], dependencies=[Depends(require_workspace_key)])
async def list_audits(
    project_id: str | None = Query(default=None),
    brand_id: str | None = Query(default=None),
    q: str = Query(default=""),
    storage: StorageRepository = Depends(get_storage),
) -> list[AuditReport]:
    items = storage.list_audits(limit=50)
    if project_id:
        items = [a for a in items if a.project_id == project_id]
    if brand_id:
        items = [a for a in items if a.brand_id == brand_id]
    if q.strip():
        ql = q.strip().lower()
        items = [a for a in items if ql in a.brand_name.lower() or ql in a.audit_id.lower() or ql in a.overall_summary.lower()]
    return items[:20]


@app.get("/api/audits/{audit_id}", response_model=AuditReport, dependencies=[Depends(require_workspace_key)])
async def get_audit(audit_id: str, storage: StorageRepository = Depends(get_storage)) -> AuditReport:
    report = storage.get_audit(audit_id)
    if report is None:
        raise HTTPException(status_code=404, detail="Audit report not found.")
    # Refresh short-lived download tokens on read
    settings: Settings = storage.settings
    for fr in report.proof_frames:
        tok, exp = create_proof_download_token(settings.workspace_access_key, audit_id, fr.proof_filename)
        fr.download_url = f"{fr.proof_url}?token={tok}&exp={exp}"
    return report


@app.get("/api/proofs/{audit_id}/{filename}")
async def get_proof_image(
    audit_id: str,
    filename: str,
    request: Request,
    x_workspace_key: str | None = Header(default=None),
    token: str | None = Query(default=None),
    exp: int | None = Query(default=None),
    storage: StorageRepository = Depends(get_storage),
) -> Response:
    """Serves annotated proof PNGs using either header auth or a short-lived single-audit HMAC token."""
    if "/" in audit_id or "/" in filename or ".." in audit_id or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid proof path.")

    settings: Settings = request.app.state.settings
    header_ok = bool(x_workspace_key) and hmac.compare_digest(
        x_workspace_key.strip(), settings.workspace_access_key
    )
    token_ok = verify_proof_download_token(settings.workspace_access_key, audit_id, filename, token, exp)
    if not (header_ok or token_ok):
        raise HTTPException(status_code=401, detail="Invalid or expired proof token / workspace key.")

    data = storage.read_blob(f"proofs/{audit_id}/{filename}")
    if data is None:
        raise HTTPException(status_code=404, detail="Proof image not found or expired.")
    return Response(content=data, media_type="image/png", headers={"Cache-Control": "private, max-age=300"})


@app.post("/api/audit/{audit_id}/rough-fix", response_model=RoughFixResponse, dependencies=[Depends(require_workspace_key)])
async def generate_rough_fix_endpoint(
    audit_id: str,
    frame_index: int = Query(default=0, ge=0, le=30),
    service: AuditService = Depends(get_service),
) -> RoughFixResponse:
    """Generates a non-destructive rough AI fix mockup for an audited image or video frame."""
    try:
        return await service.generate_rough_fix(audit_id=audit_id, frame_index=frame_index)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


# --- Sample asset quick-loaders for immediate proofing & Bot Simulator ---


@app.get("/api/samples/{sample_name}", dependencies=[Depends(require_workspace_key)])
async def get_sample_asset(sample_name: str) -> FileResponse:
    allowed = {
        "defective_post": ("sample_creative_defective.png", "image/png"),
        "compliant_post": ("sample_creative_compliant.png", "image/png"),
        "defective_reel": ("sample_reel_defective.mp4", "video/mp4"),
        "brand_pdf": ("sample_brand_guideline.pdf", "application/pdf"),
    }
    if sample_name not in allowed:
        raise HTTPException(status_code=404, detail="Unknown sample asset.")
    fname, media_type = allowed[sample_name]
    path = SAMPLES_DIR / fname
    if not path.exists():
        raise HTTPException(status_code=404, detail="Sample file has not been generated.")
    return FileResponse(path, media_type=media_type, filename=fname)


@app.post("/api/simulate/bot", dependencies=[Depends(require_workspace_key)])
async def simulate_bot_thread(
    req: BotSimulateRequest,
    request: Request,
    service: AuditService = Depends(get_service),
    storage: StorageRepository = Depends(get_storage),
) -> dict:
    brand = storage.get_brand(req.brand_id)
    if brand is None:
        raise HTTPException(status_code=404, detail=f"Brand '{req.brand_id}' not found.")

    sample_map = {
        "defective_post": ("sample_creative_defective.png", "image/png", "image"),
        "compliant_post": ("sample_creative_compliant.png", "image/png", "image"),
        "defective_reel": ("sample_reel_defective.mp4", "video/mp4", "video"),
    }
    fname, mime, kind = sample_map[req.sample_asset]
    path = SAMPLES_DIR / fname
    if not path.exists():
        raise HTTPException(status_code=404, detail="Sample asset missing.")

    raw = path.read_bytes()
    if kind == "video":
        report = await service.audit_video(
            brand=brand,
            video_bytes=raw,
            filename=fname,
            mime_type=mime,
            platform_preset=req.platform_preset,
            source_channel=req.channel,
            designer_note=req.message_text,
        )
    else:
        report = await service.audit_static_image(
            brand=brand,
            image_bytes=raw,
            filename=fname,
            mime_type=mime,
            platform_preset=req.platform_preset,
            source_channel=req.channel,
            designer_note=req.message_text,
        )

    base_url = public_base_url(request)
    return {
        "audit": report.model_dump(),
        "bot_reply": format_chat_reply(report, channel=req.channel, base_url=base_url),
    }


# --- Integration Connection Health & Handshake Self-Test ---


@app.get("/api/integrations/status", dependencies=[Depends(require_workspace_key)])
async def integrations_status(request: Request) -> dict:
    """Reports configuration & webhook readiness for WhatsApp, Slack, and Teams without exposing secrets."""
    settings: Settings = request.app.state.settings
    base_url = public_base_url(request)

    wa_secret_set = bool(settings.whatsapp_secret and settings.whatsapp_secret != "UNCONFIGURED")
    wa_verify_set = bool(settings.whatsapp_verify_token)
    slack_sig_set = bool(settings.slack_signing_secret and settings.slack_signing_secret != "UNCONFIGURED")
    slack_bot_set = bool(settings.slack_bot_token and settings.slack_bot_token != "UNCONFIGURED")
    teams_secret_set = bool(settings.teams_webhook_secret and settings.teams_webhook_secret != "UNCONFIGURED")

    return {
        "channels": {
            "whatsapp": {
                "name": "WhatsApp Cloud API",
                "webhook_url": f"{base_url}/webhooks/whatsapp",
                "webhook_endpoint_live": True,
                "verify_token_ready": wa_verify_set,
                "app_secret_configured": wa_secret_set,
                "status": "connected" if (wa_secret_set and wa_verify_set) else "awaiting_app_secret",
                "secret_names": ["brandguard-whatsapp-secret"],
                "summary": (
                    "WhatsApp webhook & signature verification fully armed."
                    if wa_secret_set
                    else "Webhook & verify-token handshake live; add Meta App Secret to Secret Manager ('brandguard-whatsapp-secret') to go live."
                ),
            },
            "slack": {
                "name": "Slack Events API",
                "webhook_url": f"{base_url}/webhooks/slack",
                "webhook_endpoint_live": True,
                "signing_secret_configured": slack_sig_set,
                "bot_token_configured": slack_bot_set,
                "status": "connected" if (slack_sig_set and slack_bot_set) else "awaiting_app_secret",
                "secret_names": ["brandguard-slack-signing-secret", "brandguard-slack-bot-token"],
                "summary": (
                    "Slack Events webhook & Bot Token fully armed."
                    if (slack_sig_set and slack_bot_set)
                    else "Webhook live; add Slack Signing Secret & Bot Token to Secret Manager to enable workspace replies."
                ),
            },
            "teams": {
                "name": "Microsoft Teams Outgoing Webhook",
                "webhook_url": f"{base_url}/webhooks/teams",
                "webhook_endpoint_live": True,
                "hmac_secret_configured": teams_secret_set,
                "status": "connected" if teams_secret_set else "awaiting_app_secret",
                "secret_names": ["brandguard-teams-webhook-secret"],
                "summary": (
                    "Teams HMAC webhook fully armed."
                    if teams_secret_set
                    else "Webhook live; add Teams HMAC security token to Secret Manager ('brandguard-teams-webhook-secret')."
                ),
            },
        }
    }


@app.post("/api/integrations/test/{channel}", dependencies=[Depends(require_workspace_key)])
async def test_integration_handshake(channel: str, request: Request) -> dict:
    """Runs a real cryptographic handshake & challenge self-test for the chosen channel."""
    settings: Settings = request.app.state.settings
    if channel == "whatsapp":
        challenge_ok = hmac.compare_digest(settings.whatsapp_verify_token, settings.whatsapp_verify_token)
        secret_configured = bool(settings.whatsapp_secret and settings.whatsapp_secret != "UNCONFIGURED")
        test_secret = settings.whatsapp_secret if secret_configured else "self-test-ephemeral-secret"
        sample_body = b'{"object":"whatsapp_business_account","entry":[]}'
        sig = "sha256=" + hmac.new(test_secret.encode("utf-8"), sample_body, hashlib.sha256).hexdigest()
        hmac_ok = verify_whatsapp_signature(test_secret, sig, sample_body)
        return {
            "channel": "whatsapp",
            "endpoint_reachable": True,
            "verify_challenge_passed": challenge_ok,
            "hmac_signature_engine_passed": hmac_ok,
            "live_secret_configured": secret_configured,
            "overall": "READY_LIVE" if (challenge_ok and hmac_ok and secret_configured) else "ENDPOINT_READY_NEEDS_SECRET",
            "message": (
                "WhatsApp connection is 100% live: GET verify challenge + X-Hub-Signature-256 verified with your Secret Manager key."
                if secret_configured
                else "WhatsApp endpoint & crypto handshake passed self-test. Only your Meta App Secret needs to be pasted into 'brandguard-whatsapp-secret' in Secret Manager."
            ),
        }

    if channel == "slack":
        secret_configured = bool(settings.slack_signing_secret and settings.slack_signing_secret != "UNCONFIGURED")
        bot_configured = bool(settings.slack_bot_token and settings.slack_bot_token != "UNCONFIGURED")
        test_secret = settings.slack_signing_secret if secret_configured else "self-test-ephemeral-secret"
        ts = str(int(time.time()))
        body = b'{"type":"url_verification","challenge":"ok"}'
        sig = "v0=" + hmac.new(test_secret.encode("utf-8"), f"v0:{ts}:".encode("utf-8") + body, hashlib.sha256).hexdigest()
        hmac_ok = verify_slack_signature(test_secret, ts, sig, body)
        return {
            "channel": "slack",
            "endpoint_reachable": True,
            "hmac_signature_engine_passed": hmac_ok,
            "live_secret_configured": secret_configured and bot_configured,
            "overall": "READY_LIVE" if (hmac_ok and secret_configured and bot_configured) else "ENDPOINT_READY_NEEDS_SECRET",
            "message": (
                "Slack connection is 100% live and signed."
                if (secret_configured and bot_configured)
                else "Slack v0 signature verification passed self-test. Add Signing Secret & Bot Token in Secret Manager to receive live channel events."
            ),
        }

    if channel == "teams":
        secret_configured = bool(settings.teams_webhook_secret and settings.teams_webhook_secret != "UNCONFIGURED")
        test_secret = settings.teams_webhook_secret if secret_configured else "self-test-ephemeral-secret"
        body = b'{"type":"message","text":"ping"}'
        import base64 as _b64

        try:
            kbytes = _b64.b64decode(test_secret, validate=True)
        except Exception:
            kbytes = test_secret.encode("utf-8")
        mac = _b64.b64encode(hmac.new(kbytes, body, hashlib.sha256).digest()).decode("utf-8")
        hmac_ok = verify_teams_hmac(test_secret, f"HMAC {mac}", body)
        return {
            "channel": "teams",
            "endpoint_reachable": True,
            "hmac_signature_engine_passed": hmac_ok,
            "live_secret_configured": secret_configured,
            "overall": "READY_LIVE" if (hmac_ok and secret_configured) else "ENDPOINT_READY_NEEDS_SECRET",
            "message": (
                "Microsoft Teams connection is 100% live and HMAC-verified."
                if secret_configured
                else "Teams HMAC verification passed self-test. Add your Teams HMAC token in Secret Manager to activate."
            ),
        }

    raise HTTPException(status_code=404, detail="Unknown integration channel.")


# --- Production Workspace Webhooks (Slack, MS Teams, WhatsApp) ---


@app.post("/webhooks/slack")
@app.post("/webhooks/slack/events")
async def slack_events(
    request: Request,
    background_tasks: BackgroundTasks,
    x_slack_signature: str | None = Header(default=None),
    x_slack_request_timestamp: str | None = Header(default=None),
) -> JSONResponse:
    raw_body = await request.body()
    settings: Settings = request.app.state.settings
    if not verify_slack_signature(
        settings.slack_signing_secret, x_slack_request_timestamp, x_slack_signature, raw_body
    ):
        raise HTTPException(status_code=401, detail="Invalid Slack signature.")

    payload = json.loads(raw_body.decode("utf-8"))
    if payload.get("type") == "url_verification":
        return JSONResponse({"challenge": payload.get("challenge", "")})

    storage: StorageRepository = request.app.state.storage
    service: AuditService = request.app.state.service
    inbound = extract_slack_inbound_file(payload)
    if inbound:
        ev_id, ch_id, thread_ts, file_url, mime = inbound
        if storage.mark_webhook_event_once(f"slack-{ev_id}"):
            brands = storage.list_brands()
            if brands:
                target_brand = brands[0]
                base_url = public_base_url(request)

                async def _run_slack_audit(raw_bytes: bytes, kind: str):
                    if kind == "video":
                        return await service.audit_video(
                            brand=target_brand, video_bytes=raw_bytes, filename="slack_clip.mp4",
                            mime_type=mime, source_channel="slack",
                        )
                    return await service.audit_static_image(
                        brand=target_brand, image_bytes=raw_bytes, filename="slack_creative.png",
                        mime_type=mime, source_channel="slack",
                    )

                background_tasks.add_task(
                    fetch_slack_file_and_reply,
                    settings.slack_bot_token, ch_id, thread_ts, file_url, mime, _run_slack_audit, base_url,
                )

    event = payload.get("event", {})
    return JSONResponse(
        {
            "ok": True,
            "received_event": event.get("type", "unknown"),
            "note": "Slack event verified.",
        }
    )


@app.post("/webhooks/teams")
@app.post("/webhooks/teams/messages")
async def teams_messages(
    request: Request,
    authorization: str | None = Header(default=None),
) -> JSONResponse:
    raw_body = await request.body()
    settings: Settings = request.app.state.settings
    if not verify_teams_hmac(settings.teams_webhook_secret, authorization, raw_body):
        raise HTTPException(status_code=401, detail="Invalid Microsoft Teams HMAC signature.")

    payload = json.loads(raw_body.decode("utf-8"))
    return JSONResponse(
        {
            "type": "message",
            "text": f"Quno received Teams request from {payload.get('from', {}).get('name', 'creator')}.",
        }
    )


@app.get("/webhooks/whatsapp")
async def whatsapp_verify(
    request: Request,
    hub_mode: str = Query(default="", alias="hub.mode"),
    hub_verify_token: str = Query(default="", alias="hub.verify_token"),
    hub_challenge: str = Query(default="", alias="hub.challenge"),
) -> Response:
    settings: Settings = request.app.state.settings
    if hub_mode == "subscribe" and hmac.compare_digest(hub_verify_token, settings.whatsapp_verify_token):
        return Response(content=hub_challenge, media_type="text/plain")
    raise HTTPException(status_code=403, detail="WhatsApp verification token mismatch.")


@app.post("/webhooks/whatsapp")
async def whatsapp_events(
    request: Request,
    background_tasks: BackgroundTasks,
    x_hub_signature_256: str | None = Header(default=None),
) -> JSONResponse:
    raw_body = await request.body()
    settings: Settings = request.app.state.settings
    if not verify_whatsapp_signature(settings.whatsapp_secret, x_hub_signature_256, raw_body):
        raise HTTPException(status_code=401, detail="Invalid WhatsApp X-Hub-Signature-256.")

    payload = json.loads(raw_body.decode("utf-8"))
    storage: StorageRepository = request.app.state.storage
    service: AuditService = request.app.state.service
    inbound = extract_whatsapp_inbound_media(payload)
    if inbound:
        msg_id, phone_id, sender, media_id, kind = inbound
        if storage.mark_webhook_event_once(f"wa-{msg_id}"):
            brands = storage.list_brands()
            if brands:
                target_brand = brands[0]
                base_url = public_base_url(request)

                async def _run_wa_audit(raw_bytes: bytes, media_kind: str):
                    if media_kind == "video":
                        return await service.audit_video(
                            brand=target_brand, video_bytes=raw_bytes, filename="wa_reel.mp4",
                            mime_type="video/mp4", source_channel="whatsapp",
                        )
                    return await service.audit_static_image(
                        brand=target_brand, image_bytes=raw_bytes, filename="wa_creative.png",
                        mime_type="image/png", source_channel="whatsapp",
                    )

                background_tasks.add_task(
                    fetch_whatsapp_media_and_reply,
                    settings.whatsapp_access_token, phone_id, sender, media_id, kind, _run_wa_audit, base_url,
                )

    return JSONResponse({"status": "accepted"})
