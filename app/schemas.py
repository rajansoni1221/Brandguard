"""Pydantic domain schemas for BrandGuard Live."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal
from pydantic import BaseModel, Field, field_validator


Severity = Literal["FIX", "WARN", "PASS"]
AssetType = Literal["image", "video", "carousel"]
PlatformPreset = Literal[
    "auto",
    "generic",
    "reels_shorts_9_16",
    "portrait_4_5",
    "square_1_1",
    "widescreen_16_9",
    "print_bleed",
]
SourceChannel = Literal["web", "slack", "teams", "whatsapp"]
ApprovalStatus = Literal[
    "APPROVED",
    "NEEDS REVIEW",
    "Manual Review Required",
    "BLOCKED — Mandatory Fix Required",
]
BrandStatus = Literal["active", "draft", "archived"]
FindingStatus = Literal["FAIL", "WARN", "PASS", "NOT_APPLICABLE", "UNVERIFIED"]
FindingTechnique = Literal["deterministic_cv", "ocr_rule", "multimodal_ai", "hybrid"]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_hex(code: str) -> str:
    cleaned = code.strip().lstrip("#").upper()
    if len(cleaned) == 3:
        cleaned = "".join(c * 2 for c in cleaned)
    if len(cleaned) != 6 or any(c not in "0123456789ABCDEF" for c in cleaned):
        raise ValueError(f"Invalid hex color: {code!r}")
    return f"#{cleaned}"


class PhotographyGuidelines(BaseModel):
    """Art direction & photography standards evaluated separately from flat graphic hex swatches."""

    approved_shot_types: list[str] = Field(
        default_factory=lambda: ["Natural lifestyle", "Hero product editorial", "Outdoor action"],
        description="Allowed photography styles and framing types.",
    )
    color_grading_mood: str = Field(
        default="Natural filmic contrast; preserve realistic skies, skin tones, and ambient lighting.",
        max_length=300,
    )
    lighting_style: str = Field(
        default="Clean balanced key light or natural outdoor light without harsh clipped highlights.",
        max_length=300,
    )
    subject_rules: str = Field(
        default="Keep hero subjects, vehicles, and human faces unobstructed and tack-sharp.",
        max_length=300,
    )


class BrandProfileCreate(BaseModel):
    """Input payload for creating or updating a structured Brand Profile."""

    name: str = Field(..., min_length=2, max_length=80)
    primary_hex_palette: list[str] = Field(default_factory=lambda: ["#1A237E", "#FF6F00", "#FFFFFF"])
    secondary_hex_palette: list[str] = Field(default_factory=lambda: ["#111827", "#F3F4F6"])
    color_tolerance_delta: float = Field(default=55.0, ge=5.0, le=200.0)
    approved_fonts: list[str] = Field(default_factory=lambda: ["Montserrat", "Inter"])
    safe_zone_margin_pct: float = Field(default=6.0, ge=1.0, le=25.0)
    min_contrast_ratio: float = Field(default=4.5, ge=2.0, le=21.0)
    required_disclaimers: list[str] = Field(default_factory=list)
    forbidden_terms: list[str] = Field(default_factory=list)
    custom_rules: list[str] = Field(default_factory=list)
    logo_description: str = Field(
        default="Clean geometric brand mark with clear breathing room around all edges.",
        max_length=500,
    )
    photography_guidelines: PhotographyGuidelines = Field(default_factory=PhotographyGuidelines)

    @field_validator("primary_hex_palette", "secondary_hex_palette", mode="before")
    @classmethod
    def _validate_palette(cls, values: list[str] | str) -> list[str]:
        if isinstance(values, str):
            values = [item.strip() for item in values.split(",") if item.strip()]
        return [normalize_hex(v) for v in values]


class BrandProfile(BrandProfileCreate):
    """Stored Brand Profile record."""

    brand_id: str
    client_name: str = ""
    status: BrandStatus = "active"
    version: int = 1
    source_pdf_gcs_uri: str | None = None
    logo_blob_path: str | None = None
    extraction_notes: str = ""
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)


class ExtractedBrandRules(BaseModel):
    """Structured schema extracted by Gemini from an uploaded brand guideline PDF."""

    brand_name: str = Field(description="Brand or client name stated in the guideline.")
    primary_hex_palette: list[str] = Field(description="List of primary brand hex colors like #1A237E.")
    secondary_hex_palette: list[str] = Field(default_factory=list, description="Secondary/neutral hex colors.")
    approved_fonts: list[str] = Field(description="Approved brand typefaces/font families.")
    safe_zone_margin_pct: float = Field(
        default=6.0,
        description="Recommended minimum edge/logo safe-zone margin percentage (1-20).",
    )
    min_contrast_ratio: float = Field(default=4.5, description="Minimum WCAG text contrast ratio.")
    required_disclaimers: list[str] = Field(default_factory=list, description="Mandatory legal/footer phrases.")
    forbidden_terms: list[str] = Field(default_factory=list, description="Banned words or outdated claims.")
    custom_rules: list[str] = Field(default_factory=list, description="Concise objective design/logo rules.")
    logo_description: str = Field(default="", description="Short description of official logo appearance.")
    photography_guidelines: PhotographyGuidelines = Field(default_factory=PhotographyGuidelines)


class AuditFinding(BaseModel):
    """Single numbered annotation (wrong or right) on a creative or video keyframe."""

    id: int = Field(ge=1)
    severity: Severity
    category: str = Field(
        description="One of: color, safe_zone, contrast, typography, copy, occlusion, logo, platform_ui, layout, photography"
    )
    bbox_norm: list[int] = Field(
        min_length=4,
        max_length=4,
        description="Normalized [y_min, x_min, y_max, x_max] in 0..1000.",
    )
    timestamp_ms: int | None = None
    frame_index: int = 0
    title: str
    detail: str
    suggested_fix: str
    source: Literal["cv", "gemini", "cv+gemini"] = "gemini"
    rule_id: str = ""
    status: FindingStatus = "FAIL"
    hard_block: bool = False
    non_waivable: bool = False
    observed: str = ""
    expected: str = ""
    confidence: float = 0.92
    technique: FindingTechnique = "hybrid"

    @field_validator("bbox_norm")
    @classmethod
    def _clamp_bbox(cls, coords: list[int]) -> list[int]:
        clamped = [max(0, min(1000, int(c))) for c in coords]
        y1, x1, y2, x2 = clamped
        if y2 <= y1:
            y2 = min(1000, y1 + 25)
        if x2 <= x1:
            x2 = min(1000, x1 + 25)
        return [y1, x1, y2, x2]


class GeminiFindingItem(BaseModel):
    """Structured finding item returned directly by Gemini multimodal audit."""

    severity: Severity
    category: str
    bbox_norm: list[int] = Field(
        min_length=4,
        max_length=4,
        description="[y_min, x_min, y_max, x_max] integers scaled 0..1000.",
    )
    title: str
    detail: str
    suggested_fix: str


class GeminiAuditOutput(BaseModel):
    """Top-level structured output returned by Gemini for one image/frame."""

    findings: list[GeminiFindingItem] = Field(default_factory=list)
    overall_summary: str = ""


class AuditSummary(BaseModel):
    fix_count: int = 0
    warn_count: int = 0
    pass_count: int = 0
    score_pct: int = 100
    approval_status: ApprovalStatus = "APPROVED"
    category_scores: dict[str, int] = Field(
        default_factory=lambda: {
            "brand": 100,
            "copy": 100,
            "visual_photo": 100,
            "safe_zone": 100,
            "logo": 100,
        }
    )
    resolved_preset: str = "generic"
    width_px: int = 0
    height_px: int = 0
    aspect_ratio_label: str = ""
    compatible_platforms: list[str] = Field(default_factory=list)
    is_carousel_or_grid: bool = False
    tile_count: int = 1
    grid_layout: str = ""
    hard_blocker_count: int = 0
    unverified_count: int = 0
    coverage_pct: int = 100
    category_weights: dict[str, float] = Field(
        default_factory=lambda: {
            "brand": 0.30,
            "copy": 0.20,
            "visual_photo": 0.20,
            "safe_zone": 0.15,
            "logo": 0.15,
        }
    )
    category_breakdown: dict[str, dict[str, Any]] = Field(default_factory=dict)


class RoughFixResponse(BaseModel):
    """Advisory AI rough-fix visual preview (never modifies original creative files)."""

    audit_id: str
    frame_index: int = 0
    rough_fix_filename: str
    rough_fix_url: str
    download_url: str
    model_used: str
    changes_applied: list[str] = Field(default_factory=list)
    advisory_note: str = (
        "Rough AI advisory preview only — original artwork and layered source files remain intact."
    )


class AuditProofFrame(BaseModel):
    frame_index: int = 0
    label: str | None = None
    timestamp_ms: int | None = None
    timecode: str | None = None
    proof_filename: str
    proof_url: str
    download_url: str = ""
    fix_count: int = 0
    warn_count: int = 0
    pass_count: int = 0


class DirectorSignoff(BaseModel):
    """Creative Director approval or override record persisted on an AuditReport."""

    decision: Literal["APPROVED", "APPROVED_OVERRIDE", "CHANGES_REQUESTED"]
    reviewer_name: str = Field(..., min_length=2, max_length=60)
    note: str = Field(default="", max_length=400)
    signed_at: str = Field(default_factory=utc_now_iso)


class RevisionDiff(BaseModel):
    """Comparison summary between v1 (parent_audit_id) and revised v2 creative."""

    parent_audit_id: str
    resolved_issues: list[str] = Field(default_factory=list)
    remaining_issues: list[str] = Field(default_factory=list)
    new_issues: list[str] = Field(default_factory=list)
    score_delta: int = 0


class ProjectCreate(BaseModel):
    """Campaign/workstream project grouping creative assets and briefs."""

    name: str = Field(..., min_length=2, max_length=100)
    brand_id: str = Field(..., min_length=2, max_length=80)
    description: str = Field(default="", max_length=500)
    due_date: str = Field(default="", max_length=40)


class Project(ProjectCreate):
    """Stored Project record."""

    project_id: str
    status: Literal["active", "archived"] = "active"
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)


class AuditReport(BaseModel):
    """Full Creative QA proof report persisted to Firestore / local store."""

    audit_id: str
    brand_id: str
    brand_name: str
    project_id: str | None = None
    project_name: str = ""
    asset_type: AssetType
    platform_preset: PlatformPreset = "generic"
    source_channel: SourceChannel = "web"
    status: Literal["completed", "failed"] = "completed"
    model_used: str
    latency_ms: int
    summary: AuditSummary
    original_gcs_uri: str | None = None
    file_sha256: str = ""
    guideline_version: int = 1
    cache_hit: bool = False
    ocr_text_preview: str = ""
    parent_audit_id: str | None = None
    revision_diff: RevisionDiff | None = None
    director_signoff: DirectorSignoff | None = None
    proof_frames: list[AuditProofFrame] = Field(default_factory=list)
    findings: list[AuditFinding] = Field(default_factory=list)
    overall_summary: str = ""
    created_at: str = Field(default_factory=utc_now_iso)


class BotSimulateRequest(BaseModel):
    """Request model for testing Slack, Microsoft Teams, or WhatsApp workflows."""

    channel: Literal["slack", "teams", "whatsapp"] = "slack"
    brand_id: str
    platform_preset: PlatformPreset = "auto"
    message_text: str = Field(default="@Quno please QA this launch creative before client review")
    sample_asset: Literal["defective_post", "compliant_post", "defective_reel"] = "defective_post"


class CreativeConcept(BaseModel):
    """Single production-ready campaign / carousel / video concept generated by Quno."""

    title: str
    discipline: Literal["graphic_design", "video_reel", "animation", "carousel"] = "carousel"
    hook: str
    visual_direction: str
    storyboard_beats: list[str] = Field(default_factory=list)
    typography_and_color_notes: str = ""
    qa_preflight_tip: str = ""


class GroundedSource(BaseModel):
    title: str
    url: str


class IdeateResponse(BaseModel):
    """Structured creative ideation & inspiration references grounded for a locked Brand Profile."""

    brand_id: str
    brand_name: str
    brief: str
    model_used: str
    summary: str = ""
    concepts: list[CreativeConcept] = Field(default_factory=list)
    web_references: list[GroundedSource] = Field(default_factory=list)


class BriefDecodeResponse(BaseModel):
    """Structured Client Brief Decoder report: summary, gap feedback, risks, and concepts."""

    brand_id: str | None = None
    brand_name: str = "No brand selected — Brief-only analysis"
    project_id: str | None = None
    project_name: str = ""
    brand_mismatch: bool = False
    detected_brand_mention: str = ""
    mismatch_warning: str = ""
    model_used: str
    executive_summary: str
    target_audience: str = ""
    key_deliverables: list[str] = Field(default_factory=list)
    mandatory_requirements: list[str] = Field(default_factory=list)
    brief_feedback_and_gaps: list[str] = Field(default_factory=list)
    risk_flags: list[str] = Field(default_factory=list)
    unanswered_questions: list[str] = Field(default_factory=list)
    source_classifications: dict[str, str] = Field(default_factory=dict)
    suggested_ideas: list[CreativeConcept] = Field(default_factory=list)


class ContactInquiryCreate(BaseModel):
    """Agency / client inquiry submitted from the Quno Contact Us section."""

    name: str = Field(..., min_length=2, max_length=80)
    email: str = Field(..., min_length=5, max_length=120)
    company: str = Field(default="", max_length=100)
    message: str = Field(..., min_length=5, max_length=1500)


class ContactInquiry(ContactInquiryCreate):
    inquiry_id: str
    created_at: str = Field(default_factory=utc_now_iso)
