"""Orchestration service for Brand Ingestion, Static Creative Auditing, Video Keyframe Inspection, and HMAC proof tokens."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import time
import uuid
from typing import Any

from app.config import Settings
from app.cv_engine import (
    CarouselGridTile,
    build_pdf_proof_pack,
    carousel_platforms_for_tile,
    check_official_logo,
    detect_and_split_carousel_or_grid,
    detect_format_and_platforms,
    evaluate_mandatory_copy_rules,
    extract_ocr_words_tesseract,
    extract_video_keyframes,
    merge_and_renumber_findings,
    render_proof_image,
    run_cv_checks,
)
from app.gemini_auditor import GeminiAuditor
from app.schemas import (
    ApprovalStatus,
    AuditFinding,
    AuditProofFrame,
    AuditReport,
    AuditSummary,
    BrandProfile,
    BrandProfileCreate,
    BriefDecodeResponse,
    DirectorSignoff,
    IdeateResponse,
    PlatformPreset,
    RevisionDiff,
    RoughFixResponse,
    SourceChannel,
)
from app.storage import StorageRepository

CATEGORY_WEIGHTS: dict[str, float] = {
    "brand": 0.30,
    "copy": 0.20,
    "visual_photo": 0.20,
    "safe_zone": 0.15,
    "logo": 0.15,
}

CATEGORY_TO_PILLAR: dict[str, str] = {
    "color": "brand",
    "typography": "brand",
    "copy": "copy",
    "photography": "visual_photo",
    "occlusion": "visual_photo",
    "contrast": "visual_photo",
    "layout": "visual_photo",
    "safe_zone": "safe_zone",
    "platform_ui": "safe_zone",
    "logo": "logo",
}


def compute_weighted_summary(
    findings: list[AuditFinding],
    resolved_preset: str,
    width_px: int = 0,
    height_px: int = 0,
    aspect_ratio_label: str = "",
    compatible_platforms: list[str] | None = None,
    is_carousel_or_grid: bool = False,
    tile_count: int = 1,
    grid_layout: str = "",
) -> AuditSummary:
    """Computes transparent weighted category scores and explicit approval status."""
    pillar_scores: dict[str, int] = {k: 100 for k in CATEGORY_WEIGHTS}
    fix_c = 0
    warn_c = 0
    pass_c = 0
    hard_block_c = 0
    unverified_c = 0

    pillar_counts: dict[str, dict[str, int]] = {
        k: {"evaluated": 0, "applicable": 0, "unverified": 0, "failed": 0, "warn": 0, "passed": 0}
        for k in CATEGORY_WEIGHTS
    }
    for item in findings:
        pillar = CATEGORY_TO_PILLAR.get(item.category.lower(), "visual_photo")
        pillar_counts[pillar]["applicable"] += 1
        if item.severity == "FIX":
            fix_c += 1
            pillar_counts[pillar]["evaluated"] += 1
            pillar_counts[pillar]["failed"] += 1
            if item.hard_block:
                hard_block_c += 1
            pillar_scores[pillar] = max(0, pillar_scores[pillar] - 35)
        elif item.severity == "WARN":
            warn_c += 1
            pillar_counts[pillar]["warn"] += 1
            if item.status == "UNVERIFIED":
                unverified_c += 1
                pillar_counts[pillar]["unverified"] += 1
            else:
                pillar_counts[pillar]["evaluated"] += 1
            pillar_scores[pillar] = max(0, pillar_scores[pillar] - 15)
        else:
            pass_c += 1
            pillar_counts[pillar]["evaluated"] += 1
            pillar_counts[pillar]["passed"] += 1

    category_breakdown: dict[str, dict[str, Any]] = {}
    for k, weight in CATEGORY_WEIGHTS.items():
        possible = round(weight * 100)
        earned = round((pillar_scores[k] / 100.0) * possible)
        cnt = pillar_counts[k]
        app_c = max(1, cnt["applicable"])
        cov = round(((cnt["applicable"] - cnt["unverified"]) / float(app_c)) * 100) if cnt["applicable"] > 0 else 100
        category_breakdown[k] = {
            "score_pct": pillar_scores[k],
            "weight_pct": possible,
            "earned": earned,
            "possible": possible,
            "evaluated": cnt["evaluated"],
            "applicable": cnt["applicable"],
            "unverified": cnt["unverified"],
            "failed": cnt["failed"],
            "coverage_pct": cov,
        }

    weighted = round(sum(pillar_scores[k] * w for k, w in CATEGORY_WEIGHTS.items()))
    weighted = max(0, min(100, int(weighted)))
    total_checks = max(1, fix_c + warn_c + pass_c)
    coverage_pct = max(0, min(100, round(((total_checks - unverified_c) / float(total_checks)) * 100)))

    if fix_c > 0 or hard_block_c > 0:
        status: ApprovalStatus = "BLOCKED — Mandatory Fix Required"
    elif unverified_c > 0 and pass_c == 0:
        status = "Manual Review Required"
    elif warn_c > 0:
        status = "NEEDS REVIEW"
    else:
        status = "APPROVED"

    return AuditSummary(
        fix_count=fix_c,
        warn_count=warn_c,
        pass_count=pass_c,
        score_pct=weighted,
        approval_status=status,
        category_scores=pillar_scores,
        category_breakdown=category_breakdown,
        unverified_count=unverified_c,
        resolved_preset=resolved_preset,
        width_px=width_px,
        height_px=height_px,
        aspect_ratio_label=aspect_ratio_label,
        compatible_platforms=compatible_platforms or [],
        is_carousel_or_grid=is_carousel_or_grid,
        tile_count=tile_count,
        grid_layout=grid_layout,
        hard_blocker_count=hard_block_c,
        coverage_pct=coverage_pct,
        category_weights=dict(CATEGORY_WEIGHTS),
    )


def create_proof_download_token(
    signing_secret: str,
    audit_id: str,
    filename: str,
    ttl_seconds: int = 900,
    now_ts: int | None = None,
) -> tuple[str, int]:
    """Issues a short-lived, single-audit HMAC download token (never exposes the master Workspace Key)."""
    exp = (int(time.time()) if now_ts is None else now_ts) + ttl_seconds
    msg = f"{audit_id}/{filename}:{exp}".encode("utf-8")
    token = hmac.new(signing_secret.encode("utf-8"), msg, hashlib.sha256).hexdigest()
    return token, exp


def verify_proof_download_token(
    signing_secret: str,
    audit_id: str,
    filename: str,
    token: str | None,
    exp: int | None,
    now_ts: int | None = None,
) -> bool:
    """Verifies a short-lived single-audit HMAC proof download token."""
    if not token or exp is None:
        return False
    current = int(time.time()) if now_ts is None else now_ts
    if current > exp:
        return False
    msg = f"{audit_id}/{filename}:{exp}".encode("utf-8")
    expected = hmac.new(signing_secret.encode("utf-8"), msg, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, token)


class AuditService:
    """High-level application service shared across Web UI, REST API, and Chat Bot webhooks."""

    def __init__(
        self,
        settings: Settings,
        storage: StorageRepository,
        auditor: GeminiAuditor,
    ) -> None:
        self.settings = settings
        self.storage = storage
        self.auditor = auditor

    def _build_proof_urls(self, audit_id: str, proof_filename: str) -> tuple[str, str]:
        proof_url = f"/api/proofs/{audit_id}/{proof_filename}"
        token, exp = create_proof_download_token(
            self.settings.workspace_access_key, audit_id, proof_filename
        )
        download_url = f"{proof_url}?token={token}&exp={exp}"
        return proof_url, download_url

    def _load_logo_bytes(self, brand: BrandProfile) -> bytes | None:
        if not brand.logo_blob_path:
            return None
        return self.storage.read_blob(brand.logo_blob_path)

    def _compute_revision_diff(self, new_report: AuditReport, parent_audit_id: str | None) -> RevisionDiff | None:
        if not parent_audit_id:
            return None
        prev = self.storage.get_audit(parent_audit_id)
        if prev is None:
            return None
        prev_issues = [f.title for f in prev.findings if f.severity in ("FIX", "WARN")]
        cur_issues = [f.title for f in new_report.findings if f.severity in ("FIX", "WARN")]
        prev_set = set(prev_issues)
        cur_set = set(cur_issues)
        return RevisionDiff(
            parent_audit_id=parent_audit_id,
            resolved_issues=[t for t in prev_issues if t not in cur_set],
            remaining_issues=[t for t in cur_issues if t in prev_set],
            new_issues=[t for t in cur_issues if t not in prev_set],
            score_delta=new_report.summary.score_pct - prev.summary.score_pct,
        )

    async def ingest_brand(
        self,
        name: str,
        pdf_bytes: bytes | None = None,
        override: BrandProfileCreate | None = None,
    ) -> BrandProfile:
        brand_id = f"brand-{uuid.uuid4().hex[:8]}"
        pdf_uri: str | None = None
        notes = "Created from structured form."
        payload = override

        if pdf_bytes:
            pdf_uri = self.storage.save_blob(
                f"brands/{brand_id}/guideline.pdf",
                pdf_bytes,
                "application/pdf",
            )
            extracted, model_used = await self.auditor.extract_brand_rules_from_pdf(
                pdf_bytes=pdf_bytes,
                fallback_brand_name=name,
            )
            notes = f"Extracted from PDF via {model_used}."
            if payload is None:
                payload = BrandProfileCreate(
                    name=name or extracted.brand_name,
                    primary_hex_palette=extracted.primary_hex_palette,
                    secondary_hex_palette=extracted.secondary_hex_palette,
                    approved_fonts=extracted.approved_fonts,
                    safe_zone_margin_pct=extracted.safe_zone_margin_pct,
                    min_contrast_ratio=extracted.min_contrast_ratio,
                    required_disclaimers=extracted.required_disclaimers,
                    forbidden_terms=extracted.forbidden_terms,
                    custom_rules=extracted.custom_rules,
                    logo_description=extracted.logo_description or "Official brand mark.",
                    photography_guidelines=extracted.photography_guidelines,
                )

        if payload is None:
            payload = BrandProfileCreate(name=name)

        profile = BrandProfile(
            brand_id=brand_id,
            source_pdf_gcs_uri=pdf_uri,
            extraction_notes=notes,
            **payload.model_dump(),
        )
        return self.storage.save_brand(profile)

    async def _audit_tile_sequence(
        self,
        audit_id: str,
        orig_uri: str | None,
        brand: BrandProfile,
        tiles: list[CarouselGridTile],
        grid_layout: str,
        source_channel: SourceChannel,
        designer_note: str,
        t0: float,
        parent_audit_id: str | None = None,
    ) -> AuditReport:
        """Shared per-slide/tile QA pipeline for composite carousels, grids, and multi-file slide uploads."""
        resolved_preset, width_px, height_px, aspect_ratio_label, compatible_platforms = carousel_platforms_for_tile(
            tiles[0].png_bytes, grid_layout, len(tiles)
        )
        logo_bytes = self._load_logo_bytes(brand)
        sem = asyncio.Semaphore(4)
        model_used = self.settings.gemini_audit_model

        async def _audit_tile(tile: CarouselGridTile):
            async with sem:
                tile_preset, _, _, _, _ = detect_format_and_platforms(tile.png_bytes, "auto")
                cv_f = await asyncio.to_thread(
                    run_cv_checks, tile.png_bytes, brand, tile_preset, tile.index, None
                )
                if logo_bytes:
                    lf = await asyncio.to_thread(check_official_logo, tile.png_bytes, logo_bytes, tile.index, None)
                    if lf is not None:
                        cv_f.append(lf)
                ai_f, summ, used = await self.auditor.audit_image_frame(
                    image_bytes=tile.png_bytes,
                    mime_type="image/png",
                    brand=brand,
                    platform_preset=tile_preset,
                    frame_index=tile.index,
                    timestamp_ms=None,
                    designer_note=f"[{tile.label}] {designer_note}".strip(),
                )
                merged = merge_and_renumber_findings(cv_f, ai_f)
                return tile, tile_preset, merged, summ, used

        results = await asyncio.gather(*[_audit_tile(t) for t in tiles])

        all_findings: list[AuditFinding] = []
        proof_frames: list[AuditProofFrame] = []
        global_id = 1
        for tile, tile_preset, tile_findings, _, used in results:
            model_used = used
            fix_c = sum(1 for f in tile_findings if f.severity == "FIX")
            warn_c = sum(1 for f in tile_findings if f.severity == "WARN")
            pass_c = sum(1 for f in tile_findings if f.severity == "PASS")
            for item in tile_findings:
                item.id = global_id
                item.title = f"[{tile.label}] {item.title}"
                global_id += 1
                all_findings.append(item)

            proof_png = await asyncio.to_thread(
                render_proof_image, tile.png_bytes, tile_findings, brand, tile_preset, tile.label
            )
            proof_filename = f"proof_slide_{tile.index}.png"
            self.storage.save_blob(f"proofs/{audit_id}/source_{tile.index}.png", tile.png_bytes, "image/png")
            self.storage.save_blob(f"proofs/{audit_id}/{proof_filename}", proof_png, "image/png")
            proof_url, download_url = self._build_proof_urls(audit_id, proof_filename)
            proof_frames.append(
                AuditProofFrame(
                    frame_index=tile.index,
                    label=tile.label,
                    timestamp_ms=None,
                    timecode=tile.label,
                    proof_filename=proof_filename,
                    proof_url=proof_url,
                    download_url=download_url,
                    fix_count=fix_c,
                    warn_count=warn_c,
                    pass_count=pass_c,
                )
            )

        summary = compute_weighted_summary(
            all_findings,
            resolved_preset=resolved_preset,
            width_px=width_px,
            height_px=height_px,
            aspect_ratio_label=aspect_ratio_label,
            compatible_platforms=compatible_platforms,
            is_carousel_or_grid=True,
            tile_count=len(tiles),
            grid_layout=grid_layout,
        )
        latency_ms = int((time.perf_counter() - t0) * 1000)
        report = AuditReport(
            audit_id=audit_id,
            brand_id=brand.brand_id,
            brand_name=brand.name,
            asset_type="carousel",
            platform_preset=resolved_preset,
            source_channel=source_channel,
            model_used=model_used,
            latency_ms=latency_ms,
            summary=summary,
            original_gcs_uri=orig_uri,
            proof_frames=proof_frames,
            findings=all_findings,
            overall_summary=(
                f"{summary.approval_status} — Detected {grid_layout} ({len(tiles)} slides/tiles) "
                f"and inspected each tile individually: {summary.fix_count} FIX, {summary.warn_count} WARN."
            ),
        )
        report.parent_audit_id = parent_audit_id
        report.revision_diff = self._compute_revision_diff(report, parent_audit_id)
        return self.storage.save_audit(report)

    async def audit_carousel_files(
        self,
        brand: BrandProfile,
        slides: list[tuple[bytes, str, str]],
        source_channel: SourceChannel = "web",
        designer_note: str = "",
        parent_audit_id: str | None = None,
    ) -> AuditReport:
        t0 = time.perf_counter()
        audit_id = f"aud-{uuid.uuid4().hex[:10]}"
        tiles: list[CarouselGridTile] = []
        orig_uri: str | None = None
        for idx, (raw, fname, mime) in enumerate(slides):
            safe = fname.replace("/", "_").replace("\\", "_")[:60] or f"slide_{idx+1}.png"
            uri = self.storage.save_blob(f"uploads/{audit_id}/{safe}", raw, mime)
            if idx == 0:
                orig_uri = uri
            _, tw, th, _, _ = detect_format_and_platforms(raw, "auto")
            tiles.append(
                CarouselGridTile(
                    index=idx,
                    row=0,
                    col=idx,
                    label=f"Slide {idx + 1}",
                    png_bytes=raw,
                    width_px=tw,
                    height_px=th,
                )
            )
        return await self._audit_tile_sequence(
            audit_id=audit_id,
            orig_uri=orig_uri,
            brand=brand,
            tiles=tiles,
            grid_layout=f"{len(tiles)}-Slide Multi-File Carousel",
            source_channel=source_channel,
            designer_note=designer_note,
            t0=t0,
            parent_audit_id=parent_audit_id,
        )

    async def audit_static_image(
        self,
        brand: BrandProfile,
        image_bytes: bytes,
        filename: str,
        mime_type: str,
        platform_preset: PlatformPreset = "auto",
        source_channel: SourceChannel = "web",
        designer_note: str = "",
        parent_audit_id: str | None = None,
    ) -> AuditReport:
        t0 = time.perf_counter()
        audit_id = f"aud-{uuid.uuid4().hex[:10]}"
        safe_name = filename.replace("/", "_").replace("\\", "_")[:80] or "creative.png"
        orig_uri = self.storage.save_blob(f"uploads/{audit_id}/{safe_name}", image_bytes, mime_type)

        # Auto-detect Carousel Strip or Multi-Post Grid inside single uploaded image
        is_grid, grid_layout, tiles = await asyncio.to_thread(detect_and_split_carousel_or_grid, image_bytes)
        if is_grid and len(tiles) >= 2:
            return await self._audit_tile_sequence(
                audit_id=audit_id,
                orig_uri=orig_uri,
                brand=brand,
                tiles=tiles,
                grid_layout=grid_layout,
                source_channel=source_channel,
                designer_note=designer_note,
                t0=t0,
                parent_audit_id=parent_audit_id,
            )

        resolved_preset, width_px, height_px, aspect_ratio_label, compatible_platforms = await asyncio.to_thread(
            detect_format_and_platforms, image_bytes, platform_preset
        )
        self.storage.save_blob(f"proofs/{audit_id}/source_0.png", image_bytes, mime_type)
        file_sha = hashlib.sha256(image_bytes).hexdigest()
        note_sha = hashlib.sha256(designer_note.strip().encode("utf-8")).hexdigest()[:12]
        cache_key = f"{brand.brand_id}_v{brand.version}_{resolved_preset}_{file_sha[:24]}_{note_sha}"
        cached = self.storage.get_cached_audit(cache_key)
        if cached is not None:
            findings = [AuditFinding.model_validate(f.model_dump()) for f in cached.findings]
            proof_bytes = await asyncio.to_thread(
                render_proof_image, image_bytes, findings, brand, resolved_preset, None
            )
            proof_filename = "proof_0.png"
            self.storage.save_blob(f"proofs/{audit_id}/{proof_filename}", proof_bytes, "image/png")
            proof_url, download_url = self._build_proof_urls(audit_id, proof_filename)
            latency_ms = int((time.perf_counter() - t0) * 1000)
            rep = AuditReport(
                audit_id=audit_id,
                brand_id=brand.brand_id,
                brand_name=brand.name,
                asset_type="image",
                platform_preset=resolved_preset,
                source_channel=source_channel,
                model_used=cached.model_used,
                latency_ms=latency_ms,
                summary=cached.summary,
                original_gcs_uri=orig_uri,
                file_sha256=file_sha,
                guideline_version=brand.version,
                cache_hit=True,
                ocr_text_preview=cached.ocr_text_preview,
                proof_frames=[
                    AuditProofFrame(
                        frame_index=0,
                        proof_filename=proof_filename,
                        proof_url=proof_url,
                        download_url=download_url,
                        fix_count=cached.summary.fix_count,
                        warn_count=cached.summary.warn_count,
                        pass_count=cached.summary.pass_count,
                    )
                ],
                findings=findings,
                overall_summary=cached.overall_summary,
            )
            rep.parent_audit_id = parent_audit_id
            rep.revision_diff = self._compute_revision_diff(rep, parent_audit_id)
            return self.storage.save_audit(rep)

        logo_bytes = self._load_logo_bytes(brand)

        cv_task = asyncio.to_thread(run_cv_checks, image_bytes, brand, resolved_preset, 0, None)
        ocr_task = asyncio.to_thread(extract_ocr_words_tesseract, image_bytes)
        ai_task = self.auditor.audit_image_frame(
            image_bytes=image_bytes,
            mime_type=mime_type,
            brand=brand,
            platform_preset=resolved_preset,
            frame_index=0,
            timestamp_ms=None,
            designer_note=designer_note,
        )
        cv_findings, (ocr_text, ocr_boxes), (ai_findings, overall_summary, model_used) = await asyncio.gather(
            cv_task, ocr_task, ai_task
        )
        if not ocr_text and self.auditor._is_live():
            ocr_text = await self.auditor.extract_ocr_text_live(image_bytes, mime_type)
        if ocr_text or brand.forbidden_terms or brand.required_disclaimers:
            cv_findings.extend(evaluate_mandatory_copy_rules(ocr_text, ocr_boxes, brand, 0, None))
        if logo_bytes:
            lf = await asyncio.to_thread(check_official_logo, image_bytes, logo_bytes, 0, None)
            if lf is not None:
                cv_findings.append(lf)

        findings = merge_and_renumber_findings(cv_findings, ai_findings)
        proof_bytes = await asyncio.to_thread(
            render_proof_image, image_bytes, findings, brand, resolved_preset, None
        )
        proof_filename = "proof_0.png"
        self.storage.save_blob(f"proofs/{audit_id}/{proof_filename}", proof_bytes, "image/png")

        summary = compute_weighted_summary(
            findings,
            resolved_preset=resolved_preset,
            width_px=width_px,
            height_px=height_px,
            aspect_ratio_label=aspect_ratio_label,
            compatible_platforms=compatible_platforms,
        )
        proof_url, download_url = self._build_proof_urls(audit_id, proof_filename)
        latency_ms = int((time.perf_counter() - t0) * 1000)

        report = AuditReport(
            audit_id=audit_id,
            brand_id=brand.brand_id,
            brand_name=brand.name,
            asset_type="image",
            platform_preset=resolved_preset,
            source_channel=source_channel,
            model_used=model_used,
            latency_ms=latency_ms,
            summary=summary,
            original_gcs_uri=orig_uri,
            file_sha256=file_sha,
            guideline_version=brand.version,
            cache_hit=False,
            ocr_text_preview=ocr_text[:300],
            proof_frames=[
                AuditProofFrame(
                    frame_index=0,
                    timestamp_ms=None,
                    timecode=None,
                    proof_filename=proof_filename,
                    proof_url=proof_url,
                    download_url=download_url,
                    fix_count=summary.fix_count,
                    warn_count=summary.warn_count,
                    pass_count=summary.pass_count,
                )
            ],
            findings=findings,
            overall_summary=overall_summary
            or f"{summary.approval_status}: {summary.fix_count} FIX, {summary.warn_count} WARN, {summary.pass_count} PASS.",
        )
        self.storage.save_cached_audit(cache_key, report)
        report.parent_audit_id = parent_audit_id
        report.revision_diff = self._compute_revision_diff(report, parent_audit_id)
        return self.storage.save_audit(report)

    async def audit_video(
        self,
        brand: BrandProfile,
        video_bytes: bytes,
        filename: str,
        mime_type: str,
        platform_preset: PlatformPreset = "auto",
        source_channel: SourceChannel = "web",
        designer_note: str = "",
        parent_audit_id: str | None = None,
    ) -> AuditReport:
        t0 = time.perf_counter()
        audit_id = f"aud-{uuid.uuid4().hex[:10]}"
        safe_name = filename.replace("/", "_").replace("\\", "_")[:80] or "reel.mp4"

        orig_uri = self.storage.save_blob(f"uploads/{audit_id}/{safe_name}", video_bytes, mime_type)

        frames = await asyncio.to_thread(
            extract_video_keyframes,
            video_bytes,
            self.settings.max_video_seconds,
            self.settings.max_video_keyframes,
        )
        resolved_preset, width_px, height_px, aspect_ratio_label, compatible_platforms = detect_format_and_platforms(
            frames[0].png_bytes, platform_preset
        )

        sem = asyncio.Semaphore(4)
        model_used = self.settings.gemini_audit_model
        summaries: list[str] = []
        logo_bytes = self._load_logo_bytes(brand)

        async def _audit_one(fr):
            async with sem:
                cv_f = await asyncio.to_thread(
                    run_cv_checks,
                    fr.png_bytes,
                    brand,
                    resolved_preset,
                    fr.frame_index,
                    fr.timestamp_ms,
                )
                if logo_bytes and fr.frame_index == 0:
                    lf = await asyncio.to_thread(check_official_logo, fr.png_bytes, logo_bytes, fr.frame_index, fr.timestamp_ms)
                    if lf is not None:
                        cv_f.append(lf)
                ai_f, summ, used = await self.auditor.audit_image_frame(
                    image_bytes=fr.png_bytes,
                    mime_type="image/png",
                    brand=brand,
                    platform_preset=resolved_preset,
                    frame_index=fr.frame_index,
                    timestamp_ms=fr.timestamp_ms,
                    designer_note=designer_note,
                )
                merged = merge_and_renumber_findings(cv_f, ai_f)
                return fr, merged, summ, used

        results, audio_findings = await asyncio.gather(
            asyncio.gather(*[_audit_one(fr) for fr in frames]),
            self.auditor.audit_video_audio_and_pacing(video_bytes, mime_type, brand),
        )

        all_findings: list[AuditFinding] = []
        proof_frames: list[AuditProofFrame] = []
        global_id = 1

        for fr, frame_findings, summ, used in results:
            model_used = used
            if summ:
                summaries.append(f"[{fr.timecode}] {summ}")

            fix_c = sum(1 for f in frame_findings if f.severity == "FIX")
            warn_c = sum(1 for f in frame_findings if f.severity == "WARN")
            pass_c = sum(1 for f in frame_findings if f.severity == "PASS")

            if fix_c > 0 or warn_c > 0 or fr.frame_index == 0:
                for item in frame_findings:
                    item.id = global_id
                    global_id += 1
                    all_findings.append(item)

                proof_png = await asyncio.to_thread(
                    render_proof_image,
                    fr.png_bytes,
                    frame_findings,
                    brand,
                    resolved_preset,
                    fr.timecode,
                )
                proof_filename = f"proof_frame_{fr.frame_index}.png"
                self.storage.save_blob(f"proofs/{audit_id}/source_{fr.frame_index}.png", fr.png_bytes, "image/png")
                self.storage.save_blob(f"proofs/{audit_id}/{proof_filename}", proof_png, "image/png")
                proof_url, download_url = self._build_proof_urls(audit_id, proof_filename)
                proof_frames.append(
                    AuditProofFrame(
                        frame_index=fr.frame_index,
                        timestamp_ms=fr.timestamp_ms,
                        timecode=fr.timecode,
                        proof_filename=proof_filename,
                        proof_url=proof_url,
                        download_url=download_url,
                        fix_count=fix_c,
                        warn_count=warn_c,
                        pass_count=pass_c,
                    )
                )

        for af in audio_findings:
            af.id = global_id
            global_id += 1
            all_findings.append(af)

        summary = compute_weighted_summary(
            all_findings,
            resolved_preset=resolved_preset,
            width_px=width_px,
            height_px=height_px,
            aspect_ratio_label=aspect_ratio_label,
            compatible_platforms=compatible_platforms,
        )
        latency_ms = int((time.perf_counter() - t0) * 1000)

        report = AuditReport(
            audit_id=audit_id,
            brand_id=brand.brand_id,
            brand_name=brand.name,
            asset_type="video",
            platform_preset=resolved_preset,
            source_channel=source_channel,
            model_used=model_used,
            latency_ms=latency_ms,
            summary=summary,
            original_gcs_uri=orig_uri,
            proof_frames=proof_frames,
            findings=all_findings,
            overall_summary=(
                f"{summary.approval_status} — Inspected {len(frames)} keyframes ({resolved_preset}); "
                f"annotated {len(proof_frames)} frame(s)."
            ),
        )
        report.parent_audit_id = parent_audit_id
        report.revision_diff = self._compute_revision_diff(report, parent_audit_id)
        return self.storage.save_audit(report)

    async def generate_rough_fix(self, audit_id: str, frame_index: int = 0) -> RoughFixResponse:
        """Creates an advisory AI rough-fix preview for an audited image or video keyframe."""
        report = self.storage.get_audit(audit_id)
        if report is None:
            raise KeyError(f"Audit '{audit_id}' not found.")
        brand = self.storage.get_brand(report.brand_id)
        if brand is None:
            raise KeyError(f"Brand '{report.brand_id}' not found.")

        source_bytes = self.storage.read_blob(f"proofs/{audit_id}/source_{frame_index}.png")
        if source_bytes is None:
            fallback_name = f"proof_frame_{frame_index}.png" if report.asset_type == "video" else "proof_0.png"
            source_bytes = self.storage.read_blob(f"proofs/{audit_id}/{fallback_name}")
        if source_bytes is None:
            raise FileNotFoundError(f"Source frame {frame_index} for audit '{audit_id}' not found.")

        frame_findings = [f for f in report.findings if f.frame_index == frame_index]
        if not frame_findings:
            frame_findings = report.findings

        rough_bytes, changes, model_used = await self.auditor.generate_rough_fix_preview(
            image_bytes=source_bytes,
            mime_type="image/png",
            brand=brand,
            findings=frame_findings,
            platform_preset=report.platform_preset,
        )
        rough_filename = f"rough_fix_{frame_index}.png"
        self.storage.save_blob(f"proofs/{audit_id}/{rough_filename}", rough_bytes, "image/png")
        rough_url, download_url = self._build_proof_urls(audit_id, rough_filename)
        return RoughFixResponse(
            audit_id=audit_id,
            frame_index=frame_index,
            rough_fix_filename=rough_filename,
            rough_fix_url=rough_url,
            download_url=download_url,
            model_used=model_used,
            changes_applied=changes,
        )

    async def ideate(
        self,
        brand: BrandProfile,
        brief: str,
        reference_image_bytes: bytes | None = None,
        reference_mime: str | None = None,
    ) -> IdeateResponse:
        return await self.auditor.ideate_creative_concepts(
            brand=brand,
            brief=brief,
            reference_image_bytes=reference_image_bytes,
            reference_mime=reference_mime,
        )

    async def decode_brief(
        self,
        brand: BrandProfile | None,
        brief_text: str = "",
        brief_pdf_bytes: bytes | None = None,
    ) -> BriefDecodeResponse:
        return await self.auditor.decode_client_brief(
            brand=brand,
            brief_text=brief_text,
            brief_pdf_bytes=brief_pdf_bytes,
            known_brands=self.storage.list_brands(),
        )

    def signoff_audit(
        self,
        audit_id: str,
        decision: str,
        reviewer_name: str,
        note: str = "",
    ) -> AuditReport:
        report = self.storage.get_audit(audit_id)
        if report is None:
            raise KeyError(f"Audit '{audit_id}' not found.")
        if report.summary.hard_blocker_count > 0 and decision == "APPROVED":
            raise ValueError(
                "Cannot issue standard APPROVED while unresolved hard blockers exist. "
                "Resolve blockers or use APPROVED_OVERRIDE with a written rationale."
            )
        if decision == "APPROVED_OVERRIDE" and any(f.non_waivable and f.severity == "FIX" for f in report.findings):
            raise ValueError("Cannot grant exception while a non-waivable mandatory rule failure exists.")
        if decision == "APPROVED_OVERRIDE" and len(note.strip()) < 5:
            raise ValueError("APPROVED_OVERRIDE requires a written rationale note (>= 5 characters).")
        report.director_signoff = DirectorSignoff(
            decision=decision,  # type: ignore[arg-type]
            reviewer_name=reviewer_name,
            note=note,
        )
        if decision in ("APPROVED", "APPROVED_OVERRIDE"):
            report.summary.approval_status = "APPROVED"
        elif decision == "CHANGES_REQUESTED":
            report.summary.approval_status = "BLOCKED — Mandatory Fix Required"
        return self.storage.save_audit(report)

    def export_pdf_pack(self, audit_id: str) -> bytes:
        report = self.storage.get_audit(audit_id)
        if report is None:
            raise KeyError(f"Audit '{audit_id}' not found.")
        imgs: list[tuple[str, bytes]] = []
        for fr in report.proof_frames:
            raw = self.storage.read_blob(f"proofs/{audit_id}/{fr.proof_filename}")
            if raw:
                lbl = fr.label or fr.timecode or f"Frame {fr.frame_index + 1}"
                imgs.append((f"Annotated Proof ({lbl})", raw))
            rf = self.storage.read_blob(f"proofs/{audit_id}/rough_fix_{fr.frame_index}.png")
            if rf:
                lbl = fr.label or fr.timecode or f"Frame {fr.frame_index + 1}"
                imgs.append((f"Quno Rough Fix Idea ({lbl})", rf))
        return build_pdf_proof_pack(report, imgs)
