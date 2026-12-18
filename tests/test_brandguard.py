"""Automated unit, API, CV/photo-exemption, HMAC token, and webhook signature tests for BrandGuard Live."""

from __future__ import annotations

import base64
import hashlib
import hmac
import io
import json
import random
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from app.audit_service import verify_proof_download_token
from app.cv_engine import (
    _place_callout_pill,
    _rects_overlap,
    evaluate_mandatory_copy_rules,
    infer_platform_preset,
    merge_and_renumber_findings,
    render_proof_image,
)
from app.main import app
from app.schemas import AuditFinding, BrandProfile

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "sample_data"
HEADERS = {"X-Workspace-Key": "dev-local-key"}


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("BRANDGUARD_STORAGE_BACKEND", "local")
    monkeypatch.setenv("BRANDGUARD_AI_MODE", "mock")
    monkeypatch.setenv("BRANDGUARD_USE_SECRET_MANAGER", "false")
    monkeypatch.setenv("BRANDGUARD_LOCAL_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("BRANDGUARD_WORKSPACE_ACCESS_KEY", "dev-local-key")
    monkeypatch.setenv("BRANDGUARD_SLACK_SIGNING_SECRET", "slack-test-secret")
    monkeypatch.setenv("BRANDGUARD_SLACK_BOT_TOKEN", "xoxb-slack-test")
    monkeypatch.setenv("BRANDGUARD_TEAMS_WEBHOOK_SECRET", base64.b64encode(b"teams-test-secret").decode())
    monkeypatch.setenv("BRANDGUARD_WHATSAPP_SECRET", "wa-test-secret")
    monkeypatch.setenv("BRANDGUARD_WHATSAPP_VERIFY_TOKEN", "wa-verify-123")

    from app.config import get_settings

    get_settings.cache_clear()
    with TestClient(app) as tc:
        yield tc
    get_settings.cache_clear()


def _make_night_sky_photo(size: tuple[int, int] = (1280, 720)) -> bytes:
    """Creates a realistic starry night-sky + terrain photographic gradient (like KV2.jpg)."""
    w, h = size
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    for y in range(h):
        t = y / float(max(1, h - 1))
        if y < int(h * 0.65):
            # Smooth night sky gradient around #1F4491 -> #3560A8
            r = int(20 + 35 * t)
            g = int(45 + 55 * t)
            b = int(115 + 60 * t)
        else:
            # Dark mountain/terrain horizon
            r, g, b = 32, 36, 42
        arr[y, :, :] = (r, g, b)
    # Subtle natural photographic sensor grain
    rng = np.random.default_rng(42)
    noise = rng.integers(-6, 7, size=(h, w, 3), dtype=np.int16)
    arr = np.clip(arr.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    img = Image.fromarray(arr, mode="RGB")
    d = ImageDraw.Draw(img)
    rgen = random.Random(7)
    for _ in range(120):
        sx = rgen.randint(4, w - 5)
        sy = rgen.randint(4, int(h * 0.58))
        d.ellipse([(sx, sy), (sx + 2, sy + 2)], fill=(235, 242, 255))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def test_health_and_ui(client: TestClient) -> None:
    res = client.get("/api/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"
    assert client.get("/healthz").status_code == 200

    ui = client.get("/")
    assert ui.status_code == 200
    assert "Quno — Creative review and approval" in ui.text
    assert "Better creative. Fewer mistakes." in ui.text
    assert "Open studio" in ui.text
    assert "Unlock workspace" in ui.text
    for retired in ("Creative QA Officer", "Unlock Quno Studio", "Sketch AI Rough Fix", "BrandGuard Live"):
        assert retired not in ui.text


def test_integration_health_and_self_test(client: TestClient) -> None:
    r = client.get("/api/integrations/status", headers=HEADERS)
    assert r.status_code == 200
    channels = r.json()["channels"]
    assert set(channels.keys()) == {"whatsapp", "slack", "teams"}
    assert channels["whatsapp"]["status"] == "connected"
    for ch in ("whatsapp", "slack", "teams"):
        rt = client.post(f"/api/integrations/test/{ch}", headers=HEADERS)
        assert rt.status_code == 200
        assert rt.json()["overall"] == "READY_LIVE"


def test_auth_required_and_query_key_rejected(client: TestClient) -> None:
    assert client.get("/api/brands").status_code == 401
    assert client.get("/api/brands?key=dev-local-key").status_code == 401
    assert client.get("/api/brands", headers={"X-Workspace-Key": "wrong"}).status_code == 401
    assert client.get("/api/brands", headers=HEADERS).status_code == 200


def test_brand_crud_pdf_and_photo_guidelines(client: TestClient) -> None:
    r = client.post(
        "/api/brands/ingest",
        headers=HEADERS,
        data={
            "name": "Studio Three",
            "primary_hex_palette": "#f60, #1a237e",
            "approved_fonts": "Inter, Montserrat",
            "safe_zone_margin_pct": "5.0",
            "photography_shot_types": "Night sky editorial, Hero SUV action",
            "photography_color_mood": "Crisp cool twilight tones",
        },
    )
    assert r.status_code == 200, r.text
    created = r.json()
    assert created["primary_hex_palette"] == ["#FF6600", "#1A237E"]
    assert created["photography_guidelines"]["approved_shot_types"] == ["Night sky editorial", "Hero SUV action"]

    with open(SAMPLES_DIR / "sample_brand_guideline.pdf", "rb") as f:
        r_pdf = client.post(
            "/api/brands/ingest",
            headers=HEADERS,
            data={"name": "Apex PDF Brand"},
            files={"pdf_file": ("guideline.pdf", f, "application/pdf")},
        )
    assert r_pdf.status_code == 200, r_pdf.text
    pdf_id = r_pdf.json()["brand_id"]

    # Interactive guideline PUT update
    r_upd = client.put(
        f"/api/brands/{pdf_id}",
        headers=HEADERS,
        json={
            "name": "Apex PDF Brand Updated",
            "primary_hex_palette": ["#112233", "#FF5500"],
            "approved_fonts": ["Inter"],
            "safe_zone_margin_pct": 8.0,
            "min_contrast_ratio": 4.5,
        },
    )
    assert r_upd.status_code == 200, r_upd.text
    assert r_upd.json()["safe_zone_margin_pct"] == 8.0
    assert r_upd.json()["version"] == 2

    assert client.delete(f"/api/brands/{pdf_id}", headers=HEADERS).status_code == 200
    assert client.delete(f"/api/brands/{pdf_id}", headers=HEADERS).status_code == 404


def test_bad_inputs_rejected(client: TestClient) -> None:
    assert client.post(
        "/api/brands/ingest", headers=HEADERS, data={"name": "Bad Hex", "primary_hex_palette": "NOT_A_HEX"}
    ).status_code == 422
    assert client.post(
        "/api/brands/ingest", headers=HEADERS, data={"name": "Bad PDF"}, files={"pdf_file": ("b.txt", b"x", "text/plain")}
    ).status_code == 400
    assert client.post(
        "/api/audit/image", headers=HEADERS, data={"brand_id": "brand-apexnova"}, files={"file": ("b.txt", b"x", "text/plain")}
    ).status_code == 400
    assert client.post(
        "/api/audit/image", headers=HEADERS, data={"brand_id": "brand-apexnova"}, files={"file": ("e.png", b"", "image/png")}
    ).status_code == 413


def test_defective_vs_compliant_weighted_scoring_and_hmac_proof_tokens(client: TestClient) -> None:
    with open(SAMPLES_DIR / "sample_creative_defective.png", "rb") as f:
        r_def = client.post(
            "/api/audit/image",
            headers=HEADERS,
            data={"brand_id": "brand-apexnova", "platform_preset": "auto"},
            files={"file": ("defective.png", f, "image/png")},
        )
    assert r_def.status_code == 200, r_def.text
    rep_def = r_def.json()
    assert rep_def["summary"]["fix_count"] >= 2
    assert rep_def["summary"]["approval_status"] == "BLOCKED — Mandatory Fix Required"
    assert rep_def["summary"]["resolved_preset"] == "square_1_1"
    assert 0 < rep_def["summary"]["score_pct"] < 80
    assert set(rep_def["summary"]["category_scores"].keys()) == {"brand", "copy", "visual_photo", "safe_zone", "logo"}

    # Master ?key= query param MUST NOT work on proof endpoint
    proof_path = rep_def["proof_frames"][0]["proof_url"]
    download_url = rep_def["proof_frames"][0]["download_url"]
    assert "dev-local-key" not in download_url
    assert client.get(f"{proof_path}?key=dev-local-key").status_code == 401
    assert client.get(proof_path).status_code == 401

    # Short-lived HMAC token works without Workspace Key header, and rejects tampering
    assert client.get(download_url).status_code == 200
    assert client.get(download_url.replace("token=", "token=00")).status_code == 401
    assert not verify_proof_download_token("dev-local-key", "aud-other", "proof_0.png", "abc", int(time.time()) + 60)

    # Header-based fetch works for UI blobs
    proof_res = client.get(proof_path, headers=HEADERS)
    assert proof_res.status_code == 200
    assert Image.open(io.BytesIO(proof_res.content)).size == (1080, 1080 + 34)

    with open(SAMPLES_DIR / "sample_creative_compliant.png", "rb") as f:
        r_ok = client.post(
            "/api/audit/image",
            headers=HEADERS,
            data={"brand_id": "brand-apexnova", "platform_preset": "auto"},
            files={"file": ("compliant.png", f, "image/png")},
        )
    assert r_ok.status_code == 200, r_ok.text
    rep_ok = r_ok.json()
    assert rep_ok["summary"]["fix_count"] == 0
    assert rep_ok["summary"]["score_pct"] > rep_def["summary"]["score_pct"]


def test_photographic_sky_and_terrain_exempt_from_hex_and_safezone_errors(client: TestClient) -> None:
    photo_bytes = _make_night_sky_photo((1280, 720))
    res = client.post(
        "/api/audit/image",
        headers=HEADERS,
        data={"brand_id": "brand-apexnova", "platform_preset": "auto"},
        files={"file": ("KV2.jpg", photo_bytes, "image/jpeg")},
    )
    assert res.status_code == 200, res.text
    rep = res.json()
    assert rep["summary"]["resolved_preset"] == "widescreen_16_9"
    assert rep["summary"]["fix_count"] == 0, f"Unexpected photo FIXes: {rep['findings']}"


def test_preset_auto_detection_and_deduplication() -> None:
    sq = io.BytesIO()
    Image.new("RGB", (1080, 1080)).save(sq, format="PNG")
    assert infer_platform_preset(sq.getvalue(), "auto") == "square_1_1"

    reel = io.BytesIO()
    Image.new("RGB", (720, 1280)).save(reel, format="PNG")
    assert infer_platform_preset(reel.getvalue(), "auto") == "reels_shorts_9_16"

    wide = io.BytesIO()
    Image.new("RGB", (1920, 1080)).save(wide, format="PNG")
    assert infer_platform_preset(wide.getvalue(), "auto") == "widescreen_16_9"

    # Overlapping CV + Gemini findings on same box merge into one
    cv_f = [AuditFinding(id=1, severity="FIX", category="contrast", bbox_norm=[500, 100, 650, 800], title="Low contrast", detail="3.2:1", suggested_fix="Fix", source="cv")]
    ai_f = [AuditFinding(id=1, severity="FIX", category="copy", bbox_norm=[510, 110, 645, 790], title="Low Contrast Body Text", detail="Hard to read", suggested_fix="Darken", source="gemini")]
    merged = merge_and_renumber_findings(cv_f, ai_f)
    assert len(merged) == 1
    assert merged[0].source == "cv+gemini"


def test_video_audit_and_invalid_video(client: TestClient) -> None:
    with open(SAMPLES_DIR / "sample_reel_defective.mp4", "rb") as f:
        r_vid = client.post(
            "/api/audit/video",
            headers=HEADERS,
            data={"brand_id": "brand-apexnova", "platform_preset": "auto"},
            files={"file": ("reel.mp4", f, "video/mp4")},
        )
    assert r_vid.status_code == 200, r_vid.text
    rep = r_vid.json()
    assert rep["asset_type"] == "video"
    assert rep["summary"]["resolved_preset"] == "reels_shorts_9_16"
    assert len(rep["proof_frames"]) >= 2
    assert any(f["category"] == "platform_ui" for f in rep["findings"])

    r_bad = client.post(
        "/api/audit/video",
        headers=HEADERS,
        data={"brand_id": "brand-apexnova"},
        files={"file": ("bad.mp4", b"not-a-real-mp4", "video/mp4")},
    )
    assert r_bad.status_code == 400


def test_callout_pills_never_overlap_or_clip() -> None:
    placed: list[tuple[int, int, int, int]] = []
    w, h = 400, 400
    for _ in range(6):
        rect = _place_callout_pill(4, 4, 120, 40, 180, 28, w, h, placed)
        assert 0 <= rect[0] < rect[2] <= w
        assert 0 <= rect[1] < rect[3] <= h
    for i in range(len(placed)):
        for j in range(i + 1, len(placed)):
            assert not _rects_overlap(placed[i], placed[j], pad=0)

    img = Image.new("RGB", (600, 600), (26, 35, 126))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    brand = BrandProfile(brand_id="b1", name="Test Brand")
    findings = [
        AuditFinding(id=1, severity="FIX", category="safe_zone", bbox_norm=[5, 5, 80, 200], title="Foreground element intrudes into 6% safe zone", detail="d", suggested_fix="f"),
        AuditFinding(id=2, severity="FIX", category="color", bbox_norm=[10, 10, 100, 250], title="Off-brand graphic fill #FF1493", detail="d", suggested_fix="f"),
        AuditFinding(id=3, severity="WARN", category="copy", bbox_norm=[850, 50, 960, 900], title="Verify mandatory disclaimer presence", detail="d", suggested_fix="f"),
        AuditFinding(id=4, severity="PASS", category="contrast", bbox_norm=[300, 100, 450, 500], title="Strong legibility & contrast (9.2:1)", detail="d", suggested_fix="f"),
    ]
    out_png = render_proof_image(buf.getvalue(), findings, brand, "generic", "00:00:01.000")
    assert Image.open(io.BytesIO(out_png)).size == (600, 634)


def test_webhook_signatures_and_bot_simulator(client: TestClient) -> None:
    for ch in ("slack", "teams", "whatsapp"):
        r = client.post(
            "/api/simulate/bot",
            headers=HEADERS,
            json={"channel": ch, "brand_id": "brand-apexnova", "sample_asset": "defective_post"},
        )
        assert r.status_code == 200, r.text
        assert r.json()["bot_reply"]["channel_type"] == ch
        assert "token=" in r.json()["bot_reply"]["proof_url"]

    body = json.dumps({"type": "url_verification", "challenge": "abc-123"}).encode()
    ts = str(int(time.time()))
    sig = "v0=" + hmac.new(b"slack-test-secret", f"v0:{ts}:".encode() + body, hashlib.sha256).hexdigest()
    assert client.post("/webhooks/slack", content=body).status_code == 401
    r_slack = client.post(
        "/webhooks/slack",
        content=body,
        headers={"X-Slack-Request-Timestamp": ts, "X-Slack-Signature": sig},
    )
    assert r_slack.status_code == 200 and r_slack.json()["challenge"] == "abc-123"

    t_body = json.dumps({"from": {"name": "Rajan"}}).encode()
    t_mac = base64.b64encode(hmac.new(b"teams-test-secret", t_body, hashlib.sha256).digest()).decode()
    assert client.post("/webhooks/teams", content=t_body, headers={"Authorization": f"HMAC {t_mac}"}).status_code == 200
    assert client.post("/webhooks/teams", content=t_body, headers={"Authorization": "HMAC bad"}).status_code == 401

    r_wa_get = client.get("/webhooks/whatsapp?hub.mode=subscribe&hub.verify_token=wa-verify-123&hub.challenge=999")
    assert r_wa_get.status_code == 200 and r_wa_get.text == "999"
    w_body = json.dumps({"entry": []}).encode()
    w_sig = "sha256=" + hmac.new(b"wa-test-secret", w_body, hashlib.sha256).hexdigest()
    assert client.post("/webhooks/whatsapp", content=w_body, headers={"X-Hub-Signature-256": w_sig}).status_code == 200
    assert client.post("/webhooks/whatsapp", content=w_body, headers={"X-Hub-Signature-256": "sha256=bad"}).status_code == 401


def test_proof_path_traversal_blocked(client: TestClient) -> None:
    res = client.get("/api/proofs/..%2Fetc/passwd", headers=HEADERS)
    assert res.status_code in (400, 404)


def test_auto_platform_matching_and_rough_fix(client: TestClient) -> None:
    from app.cv_engine import detect_format_and_platforms

    for dims, expected_plat in [
        ((1080, 1920), "Instagram Reels"),
        ((1080, 1350), "Instagram Portrait Feed (4:5)"),
        ((1080, 1080), "WhatsApp Business Catalog"),
        ((1920, 1080), "YouTube Widescreen"),
        ((1600, 1200), "Print Flyer / Magazine Proof"),
    ]:
        buf = io.BytesIO()
        Image.new("RGB", dims).save(buf, format="PNG")
        _, w, h, _, plats = detect_format_and_platforms(buf.getvalue(), "auto")
        assert (w, h) == dims
        assert expected_plat in plats

    # Ensure UI has no manual Instagram/platform dropdown, separates public site and workspace, and includes Quno + SW
    r_ui = client.get("/")
    assert r_ui.status_code == 200
    assert 'id="proofPreset"' not in r_ui.text
    assert "/static/quno.png" in r_ui.text
    assert "appShell" in r_ui.text
    assert "view-review" in r_ui.text
    assert "Run review" in r_ui.text
    assert "Generate concept preview" in r_ui.text
    assert client.get("/static/manifest.webmanifest").status_code == 200
    assert "Creative QA Officer" not in client.get("/static/manifest.webmanifest").text
    assert client.get("/static/sw.js").status_code == 200

    # End-to-end static image audit -> rough-fix generation
    with open(SAMPLES_DIR / "sample_creative_defective.png", "rb") as f:
        r_aud = client.post(
            "/api/audit/image",
            headers=HEADERS,
            data={"brand_id": "brand-apexnova", "platform_preset": "auto"},
            files={"file": ("defective.png", f, "image/png")},
        )
    assert r_aud.status_code == 200
    rep = r_aud.json()
    assert "Instagram Square Feed" in rep["summary"]["compatible_platforms"]
    assert rep["summary"]["width_px"] > 0

    r_rf = client.post(f"/api/audit/{rep['audit_id']}/rough-fix?frame_index=0", headers=HEADERS)
    assert r_rf.status_code == 200, r_rf.text
    rf = r_rf.json()
    assert "token=" in rf["download_url"]
    assert len(rf["changes_applied"]) >= 1
    r_img = client.get(rf["download_url"])
    assert r_img.status_code == 200 and r_img.content[:4] == b"\x89PNG"


def test_carousel_grid_auto_split_and_ideation(client: TestClient) -> None:
    from PIL import ImageDraw
    from app.cv_engine import detect_and_split_carousel_or_grid

    # 1) 2x2 social post grid separated by crisp 18px white gutters (Tile 3 has off-brand magenta + edge intrusion)
    sheet = Image.new("RGB", (818, 818), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    boxes = [(0, 0, 400, 400), (418, 0, 818, 400), (0, 418, 400, 818), (418, 418, 818, 818)]
    for idx, (x1, y1, x2, y2) in enumerate(boxes):
        d.rectangle([(x1, y1), (x2 - 1, y2 - 1)], fill=(26, 35, 126))
        d.rectangle([(x1 + 90, y1 + 140), (x2 - 90, y1 + 230)], fill=(255, 111, 0))
        if idx == 2:
            # Off-brand neon magenta block touching tile's left edge
            d.rectangle([(x1 + 4, y1 + 10), (x1 + 140, y1 + 85)], fill=(255, 0, 180))
    buf = io.BytesIO()
    sheet.save(buf, format="PNG")

    is_grid, layout, tiles = detect_and_split_carousel_or_grid(buf.getvalue())
    assert is_grid is True and len(tiles) == 4 and "2×2" in layout

    r_grid = client.post(
        "/api/audit/image",
        headers=HEADERS,
        data={"brand_id": "brand-apexnova", "platform_preset": "auto"},
        files={"file": ("grid_2x2.png", buf.getvalue(), "image/png")},
    )
    assert r_grid.status_code == 200, r_grid.text
    g_rep = r_grid.json()
    assert g_rep["asset_type"] == "carousel"
    assert g_rep["summary"]["is_carousel_or_grid"] is True
    assert g_rep["summary"]["tile_count"] == 4
    assert len(g_rep["proof_frames"]) == 4
    assert any(f["category"] == "color" and "R2·C1" in f["title"] for f in g_rep["findings"])

    # 2) Seamless 3-slide 1:1 horizontal carousel strip (1800x600)
    strip = Image.new("RGB", (1800, 600), (26, 35, 126))
    sd = ImageDraw.Draw(strip)
    for i in range(3):
        sd.rectangle([(i * 600 + 120, 180), (i * 600 + 480, 320)], fill=(255, 111, 0))
    sbuf = io.BytesIO()
    strip.save(sbuf, format="PNG")
    is_strip, slayout, stiles = detect_and_split_carousel_or_grid(sbuf.getvalue())
    assert is_strip is True and len(stiles) == 3 and "Carousel" in slayout

    # 3) Normal 16:9 single banner must NOT be falsely split
    wide = Image.new("RGB", (1280, 720), (26, 35, 126))
    ImageDraw.Draw(wide).rectangle([(300, 200), (980, 480)], fill=(255, 111, 0))
    wbuf = io.BytesIO()
    wide.save(wbuf, format="PNG")
    is_w, _, _ = detect_and_split_carousel_or_grid(wbuf.getvalue())
    assert is_w is False

    # 4) Multi-file carousel endpoint + per-slide Rough Fix
    with open(SAMPLES_DIR / "sample_creative_defective.png", "rb") as f1, open(
        SAMPLES_DIR / "sample_creative_compliant.png", "rb"
    ) as f2:
        r_multi = client.post(
            "/api/audit/carousel",
            headers=HEADERS,
            data={"brand_id": "brand-apexnova"},
            files=[
                ("files", ("slide1.png", f1, "image/png")),
                ("files", ("slide2.png", f2, "image/png")),
            ],
        )
    assert r_multi.status_code == 200, r_multi.text
    m_rep = r_multi.json()
    assert m_rep["summary"]["tile_count"] == 2
    assert len(m_rep["proof_frames"]) == 2
    assert client.post(f"/api/audit/{m_rep['audit_id']}/rough-fix?frame_index=1", headers=HEADERS).status_code == 200

    # 5) Creative ideation endpoint
    r_id = client.post(
        "/api/ideate",
        headers=HEADERS,
        data={"brand_id": "brand-apexnova", "brief": "Summer launch carousel and kinetic reel"},
    )
    assert r_id.status_code == 200, r_id.text
    id_data = r_id.json()
    assert len(id_data["concepts"]) == 3
    assert any(c["discipline"] == "carousel" for c in id_data["concepts"])


def test_logo_matching_brief_decoder_revision_pdf_and_contact(client: TestClient) -> None:
    from PIL import ImageDraw
    from app.cv_engine import check_official_logo

    # 1) Official logo PNG upload + deterministic proportion match vs stretch detection
    logo = Image.new("RGBA", (140, 70), (0, 0, 0, 0))
    ld = ImageDraw.Draw(logo)
    ld.rectangle([(8, 8), (132, 62)], fill=(255, 111, 0, 255), outline=(255, 255, 255, 255), width=4)
    ld.ellipse([(24, 20), (54, 50)], fill=(26, 35, 126, 255))
    lbuf = io.BytesIO()
    logo.save(lbuf, format="PNG")

    r_logo = client.post(
        "/api/brands/brand-apexnova/logo",
        headers=HEADERS,
        files={"file": ("logo.png", lbuf.getvalue(), "image/png")},
    )
    assert r_logo.status_code == 200, r_logo.text
    assert r_logo.json()["logo_blob_path"]

    # Creative containing exact unstretched logo -> PASS
    clean = Image.new("RGB", (800, 800), (26, 35, 126))
    clean.paste(logo.resize((160, 80)), (60, 60), logo.resize((160, 80)))
    cbuf = io.BytesIO()
    clean.save(cbuf, format="PNG")
    f_ok = check_official_logo(cbuf.getvalue(), lbuf.getvalue())
    assert f_ok is not None and f_ok.severity == "PASS"

    # Creative containing stretched 1.38x logo -> FIX distortion caught
    stretched = Image.new("RGB", (800, 800), (26, 35, 126))
    st_logo = logo.resize((220, 80))
    stretched.paste(st_logo, (60, 60), st_logo)
    sbuf = io.BytesIO()
    stretched.save(sbuf, format="PNG")
    f_bad = check_official_logo(sbuf.getvalue(), lbuf.getvalue())
    assert f_bad is not None and f_bad.severity == "FIX"

    # 2) Client Brief Decoder spots gaps + forbidden term risk
    r_brief = client.post(
        "/api/brief/decode",
        headers=HEADERS,
        data={
            "brand_id": "brand-apexnova",
            "brief_text": "Need launch posts calling our drink CHEAP and fast.",
        },
    )
    assert r_brief.status_code == 200, r_brief.text
    bd = r_brief.json()
    assert bd["executive_summary"]
    assert len(bd["brief_feedback_and_gaps"]) >= 1
    assert any("CHEAP" in r for r in bd["risk_flags"])
    assert len(bd["suggested_ideas"]) >= 2

    # 3) Revision Diff (v1 -> v2), Director Sign-off, & Multi-Page PDF Pack
    with open(SAMPLES_DIR / "sample_creative_defective.png", "rb") as f1:
        v1 = client.post(
            "/api/audit/image", headers=HEADERS, data={"brand_id": "brand-apexnova"},
            files={"file": ("v1.png", f1, "image/png")},
        ).json()
    with open(SAMPLES_DIR / "sample_creative_compliant.png", "rb") as f2:
        v2 = client.post(
            "/api/audit/image", headers=HEADERS,
            data={"brand_id": "brand-apexnova", "parent_audit_id": v1["audit_id"]},
            files={"file": ("v2.png", f2, "image/png")},
        ).json()
    assert v2["revision_diff"] is not None
    assert v2["revision_diff"]["score_delta"] > 0
    assert len(v2["revision_diff"]["resolved_issues"]) >= 2

    r_so = client.post(
        f"/api/audits/{v2['audit_id']}/signoff",
        headers=HEADERS,
        json={"decision": "APPROVED_OVERRIDE", "reviewer_name": "Rajan", "note": "Good to ship"},
    )
    assert r_so.status_code == 200
    assert r_so.json()["director_signoff"]["reviewer_name"] == "Rajan"

    r_pdf = client.get(f"/api/audits/{v2['audit_id']}/pdf", headers=HEADERS)
    assert r_pdf.status_code == 200
    assert r_pdf.content[:4] == b"%PDF"

    # 4) Contact Us + UI live Quno elements
    r_c = client.post(
        "/api/contact",
        json={"name": "Rajan", "email": "rajan@studio.io", "company": "Apex", "message": "Rollout Quno"},
    )
    assert r_c.status_code == 200 and r_c.json()["inquiry_id"].startswith("inq-")

    ui_html = client.get("/").text
    for marker in ("appShell", "view-overview", "view-projects", "view-brands", "view-review", "view-reviews", "view-briefs", "sw.js", "Open studio"):
        assert marker in ui_html


def test_five_repeat_determinism_and_web_vs_chat_parity(client: TestClient) -> None:
    """Running the exact same image 10 times or via chat simulator must yield identical findings & score."""
    img_path = SAMPLES_DIR / "sample_creative_defective.png"
    img_bytes = img_path.read_bytes()

    runs = []
    for _ in range(10):
        r = client.post(
            "/api/audit/image",
            headers=HEADERS,
            data={"brand_id": "brand-apexnova", "designer_note": "Limited offer"},
            files={"file": ("sample_creative_defective.png", img_bytes, "image/png")},
        )
        assert r.status_code == 200
        runs.append(r.json())

    base = runs[0]
    assert set(base["summary"]["category_breakdown"].keys()) == {"brand", "copy", "visual_photo", "safe_zone", "logo"}
    base_sig = [(f["rule_id"], f["status"], f["severity"], f["category"], f["bbox_norm"]) for f in base["findings"]]
    for idx, run in enumerate(runs[1:], start=2):
        assert run["summary"]["score_pct"] == base["summary"]["score_pct"]
        assert run["summary"]["approval_status"] == base["summary"]["approval_status"]
        assert run["cache_hit"] is True, f"Run {idx} should hit deterministic audit cache"
        sig = [(f["rule_id"], f["status"], f["severity"], f["category"], f["bbox_norm"]) for f in run["findings"]]
        assert sig == base_sig

    # Parity check with Chat Simulator endpoint
    r_bot = client.post(
        "/api/simulate/bot",
        headers=HEADERS,
        json={
            "channel": "slack",
            "brand_id": "brand-apexnova",
            "sample_asset": "defective_post",
            "message_text": "@Quno please check",
        },
    )
    assert r_bot.status_code == 200
    bot_audit = r_bot.json()["audit"]
    assert bot_audit["summary"]["score_pct"] == base["summary"]["score_pct"]
    assert bot_audit["summary"]["approval_status"] == base["summary"]["approval_status"]
    assert [(f["rule_id"], f["status"]) for f in bot_audit["findings"]] == [
        (f["rule_id"], f["status"]) for f in base["findings"]
    ]


def test_deterministic_ocr_copy_rules_and_reconciliation() -> None:
    """Word-boundary copy rules must flag banned terms + missing disclaimers; reconciliation suppresses conflicting PASS."""
    from app.schemas import AuditFinding, BrandProfile

    brand = BrandProfile(
        brand_id="brand-copy-test",
        name="CopyTest",
        forbidden_terms=["CHEAP", "GUARANTEED"],
        required_disclaimers=["Terms apply."],
    )
    # "CHEAPEST" should NOT trigger "CHEAP" because of word boundaries, whereas "CHEAP" MUST trigger.
    findings_clean_substr = evaluate_mandatory_copy_rules(
        ocr_text="THE CHEAPEST FLIGHT TODAY. Terms apply.",
        ocr_boxes=[],
        brand=brand,
    )
    assert not any(f.rule_id == "RULE-COPY-FORBIDDEN" for f in findings_clean_substr)
    assert not any(f.severity == "FIX" and f.category == "copy" for f in findings_clean_substr)

    findings_violation = evaluate_mandatory_copy_rules(
        ocr_text="BUY CHEAP TICKETS NOW",
        ocr_boxes=[],
        brand=brand,
    )
    assert any(f.rule_id == "RULE-COPY-FORBIDDEN" and f.hard_block and f.severity == "FIX" for f in findings_violation)
    assert any(f.category == "copy" and f.severity == "FIX" and "disclaimer" in f.title.lower() for f in findings_violation)

    # Conflict reconciliation: a PASS in logo overlapping a FIX in safe_zone must be suppressed
    fix_f = AuditFinding(
        id=1,
        rule_id="SAFEZONE-EDGE",
        status="FAIL",
        severity="FIX",
        category="safe_zone",
        title="Logo inside edge safe zone",
        detail="Too close to top edge.",
        suggested_fix="Move down.",
        bbox_norm=[20, 20, 120, 200],
        hard_block=True,
    )
    pass_f = AuditFinding(
        id=2,
        rule_id="LOGO-MATCH",
        status="PASS",
        severity="PASS",
        category="logo",
        title="Brand mark verified",
        detail="Logo verified.",
        suggested_fix="No change.",
        bbox_norm=[25, 25, 115, 195],
    )
    merged = merge_and_renumber_findings([fix_f], [pass_f])
    assert len(merged) == 1
    assert merged[0].rule_id == "SAFEZONE-EDGE"


def test_brief_decoder_no_brand_and_mismatch_and_brand_lifecycle(client: TestClient) -> None:
    """Brief Decoder works without brand, flags mismatch, and Brand Library supports duplicate names + archive/restore."""
    r_no_brand = client.post(
        "/api/brief/decode",
        headers=HEADERS,
        data={"brief_text": "Launch summer campaign for urban runners with 1080x1350 social post and crisp CTA."},
    )
    assert r_no_brand.status_code == 200
    d_nb = r_no_brand.json()
    assert d_nb["brand_id"] is None
    assert "No brand selected" in d_nb["brand_name"]
    assert d_nb["brand_mismatch"] is False

    r_mismatch = client.post(
        "/api/brief/decode",
        headers=HEADERS,
        data={
            "brand_id": "brand-apexnova",
            "brief_text": "Create a product launch deck for Cedar Studio minimalist furniture collection.",
        },
    )
    assert r_mismatch.status_code == 200
    d_mm = r_mismatch.json()
    assert d_mm["brand_mismatch"] is True
    assert d_mm["mismatch_warning"]

    # Create two duplicate-named brands ("Philips") and verify distinct brand_ids + duplicate/archive/restore
    b1 = client.post("/api/brands/ingest", headers=HEADERS, data={"name": "Philips", "primary_hex_palette": "#003399"}).json()
    b2 = client.post("/api/brands/ingest", headers=HEADERS, data={"name": "Philips", "primary_hex_palette": "#0066CC"}).json()
    assert b1["brand_id"] != b2["brand_id"]

    dup = client.post(f"/api/brands/{b1['brand_id']}/duplicate", headers=HEADERS).json()
    assert dup["brand_id"] != b1["brand_id"]
    assert "(Copy)" in dup["name"]

    arch = client.post(f"/api/brands/{b2['brand_id']}/archive", headers=HEADERS)
    assert arch.status_code == 200
    assert arch.json()["status"] == "archived"

    active_ids = {b["brand_id"] for b in client.get("/api/brands", headers=HEADERS).json()}
    assert b2["brand_id"] not in active_ids

    all_ids = {b["brand_id"] for b in client.get("/api/brands?include_archived=true", headers=HEADERS).json()}
    assert b2["brand_id"] in all_ids

    rest = client.post(f"/api/brands/{b2['brand_id']}/restore", headers=HEADERS)
    assert rest.status_code == 200
    assert rest.json()["status"] == "active"


def test_hard_blocker_signoff_gate_and_original_hash(client: TestClient) -> None:
    """Assets with hard blockers cannot be cleanly APPROVED and must preserve original file SHA-256."""
    img_bytes = (SAMPLES_DIR / "sample_creative_defective.png").read_bytes()
    expected_sha = hashlib.sha256(img_bytes).hexdigest()

    r_aud = client.post(
        "/api/audit/image",
        headers=HEADERS,
        data={"brand_id": "brand-apexnova"},
        files={"file": ("sample_creative_defective.png", img_bytes, "image/png")},
    )
    assert r_aud.status_code == 200
    report = r_aud.json()
    assert report["file_sha256"] == expected_sha
    assert report["summary"]["hard_blocker_count"] >= 1

    # Standard APPROVED must be blocked (HTTP 400)
    r_bad = client.post(
        f"/api/audits/{report['audit_id']}/signoff",
        headers=HEADERS,
        json={"decision": "APPROVED", "reviewer_name": "Rajan", "note": "Trying to approve"},
    )
    assert r_bad.status_code == 400

    # APPROVED_OVERRIDE without rationale must also be blocked (HTTP 400)
    r_short = client.post(
        f"/api/audits/{report['audit_id']}/signoff",
        headers=HEADERS,
        json={"decision": "APPROVED_OVERRIDE", "reviewer_name": "Rajan", "note": "ok"},
    )
    assert r_short.status_code == 400

    # APPROVED_OVERRIDE with explicit rationale succeeds
    r_ok = client.post(
        f"/api/audits/{report['audit_id']}/signoff",
        headers=HEADERS,
        json={"decision": "APPROVED_OVERRIDE", "reviewer_name": "Rajan", "note": "Legal approved exception #442"},
    )
    assert r_ok.status_code == 200
    assert r_ok.json()["director_signoff"]["decision"] == "APPROVED_OVERRIDE"


def test_httponly_cookie_auth_and_projects_crud(client: TestClient) -> None:
    """HttpOnly session cookie unlocks workspace without localStorage key; Projects CRUD supports create/archive/restore."""
    bad = client.post("/api/auth/unlock", json={"workspace_key": "wrong-key"})
    assert bad.status_code == 401

    ok = client.post("/api/auth/unlock", json={"workspace_key": "dev-local-key"})
    assert ok.status_code == 200
    assert ok.json()["unlocked"] is True
    assert client.get("/api/auth/session").json()["authenticated"] is True

    # Cookie-authenticated project creation (no X-Workspace-Key header!)
    p = client.post(
        "/api/projects",
        json={"name": "Q3 Launch", "brand_id": "brand-apexnova", "description": "Social rollout"},
    )
    assert p.status_code == 200
    pid = p.json()["project_id"]

    assert client.post(f"/api/projects/{pid}/archive").json()["status"] == "archived"
    active_ids = {x["project_id"] for x in client.get("/api/projects").json()}
    assert pid not in active_ids

    assert client.post(f"/api/projects/{pid}/restore").json()["status"] == "active"
    client.post("/api/auth/logout")
    assert client.get("/api/auth/session").json()["authenticated"] is False
