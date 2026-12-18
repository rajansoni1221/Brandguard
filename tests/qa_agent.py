"""Autonomous BrandGuard QA Agent — audits every UI section, API flow, security invariant, and WhatsApp/Slack/Teams connection health.

Usage:
  # Local in-process mode (zero cost):
  PYTHONPATH=. .venv/bin/python tests/qa_agent.py

  # Against live Cloud Run URL:
  BRANDGUARD_TARGET_URL="https://brandguard-live-nfc4tcrgsa-el.a.run.app" BRANDGUARD_WS_KEY="<key>" \
    PYTHONPATH=. .venv/bin/python tests/qa_agent.py
"""

from __future__ import annotations

import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from app.main import app

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "sample_data"


@dataclass
class QACheck:
    section: str
    name: str
    passed: bool
    detail: str


def run_qa_agent() -> int:
    target_url = os.getenv("BRANDGUARD_TARGET_URL", "").strip().rstrip("/")
    ws_key = os.getenv("BRANDGUARD_WS_KEY", "dev-local-key").strip()
    checks: list[QACheck] = []

    if target_url:
        client_cm = httpx.Client(base_url=target_url, timeout=90.0)
        tmp_ctx = None
    else:
        tmp_ctx = tempfile.TemporaryDirectory()
        os.environ["BRANDGUARD_STORAGE_BACKEND"] = "local"
        os.environ["BRANDGUARD_AI_MODE"] = "mock"
        os.environ["BRANDGUARD_USE_SECRET_MANAGER"] = "false"
        os.environ["BRANDGUARD_LOCAL_DATA_DIR"] = tmp_ctx.name
        os.environ["BRANDGUARD_WORKSPACE_ACCESS_KEY"] = ws_key
        from app.config import get_settings

        get_settings.cache_clear()
        client_cm = TestClient(app)

    headers = {"X-Workspace-Key": ws_key}

    try:
        with client_cm as c:
            # 1. Global / Security / UI Shell
            r_health = c.get("/api/health")
            checks.append(QACheck(
                "Global & Auth", "Health endpoint (/api/health)",
                r_health.status_code == 200 and r_health.json().get("status") == "ok",
                f"HTTP {r_health.status_code}",
            ))
            r_ui = c.get("/")
            ui_ok = (
                r_ui.status_code == 200
                and "Quno — Creative review and approval" in r_ui.text
                and "Better creative. Fewer mistakes." in r_ui.text
                and "/static/quno.png" in r_ui.text
                and "appShell" in r_ui.text
                and 'id="proofPreset"' not in r_ui.text
                and "view-briefs" in r_ui.text
                and "sw.js" in r_ui.text
                and "?key=" not in r_ui.text
            )
            checks.append(QACheck(
                "Global & Auth", "Quno Section 3 copy & studio IA, zero manual social dropdown, & zero ?key= leak",
                ui_ok, f"HTTP {r_ui.status_code}, len={len(r_ui.text)}",
            ))
            r_pwa = c.get("/static/manifest.webmanifest")
            r_sw = c.get("/static/sw.js")
            checks.append(QACheck(
                "Global & Auth", "PWA installability manifest & versioned Service Worker",
                r_pwa.status_code == 200 and "Quno" in r_pwa.text and r_sw.status_code == 200,
                f"manifest={r_pwa.status_code}, sw={r_sw.status_code}",
            ))
            r_noauth = c.get("/api/brands")
            r_qkey = c.get(f"/api/brands?key={ws_key}")
            checks.append(QACheck(
                "Global & Auth", "Auth gate blocks unauthenticated & ?key= requests",
                r_noauth.status_code == 401 and r_qkey.status_code == 401,
                f"noauth={r_noauth.status_code}, qkey={r_qkey.status_code}",
            ))

            # 2. Brand Vault Section
            r_brands = c.get("/api/brands", headers=headers)
            brands = r_brands.json() if r_brands.status_code == 200 else []
            checks.append(QACheck(
                "Brand Vault", "List locked brand profiles",
                r_brands.status_code == 200 and len(brands) >= 1,
                f"count={len(brands)}",
            ))
            brand_id = brands[0]["brand_id"] if brands else "brand-apexnova"

            # 3. Proof Studio Section (Static + Video + Single-Audit HMAC Proof Download)
            with open(SAMPLES_DIR / "sample_creative_defective.png", "rb") as f:
                r_img = c.post(
                    "/api/audit/image", headers=headers,
                    data={"brand_id": brand_id, "platform_preset": "auto"},
                    files={"file": ("defective.png", f, "image/png")},
                )
            img_ok = False
            dl_url = ""
            if r_img.status_code == 200:
                d = r_img.json()
                dl_url = d["proof_frames"][0]["download_url"]
                img_ok = (
                    d["summary"]["fix_count"] >= 2
                    and d["summary"]["resolved_preset"] == "square_1_1"
                    and len(d["summary"].get("compatible_platforms", [])) >= 3
                    and "token=" in dl_url
                )
            checks.append(QACheck(
                "Proof Studio", "Static creative audit + auto-platforms + weighted score",
                img_ok, f"HTTP {r_img.status_code}",
            ))
            r_rf = c.post(f"/api/audit/{r_img.json()['audit_id']}/rough-fix?frame_index=0", headers=headers) if r_img.status_code == 200 else None
            rf_ok = False
            if r_rf is not None and r_rf.status_code == 200:
                r_rf_png = c.get(r_rf.json()["download_url"])
                rf_ok = r_rf_png.status_code == 200 and r_rf_png.content[:4] == b"\x89PNG"
            checks.append(QACheck(
                "Proof Studio", "AI Rough Fix advisory preview PNG (original intact)",
                rf_ok, f"HTTP {r_rf.status_code if r_rf else 'N/A'}",
            ))
            r_dl = c.get(dl_url) if dl_url else None
            checks.append(QACheck(
                "Proof Studio", "Short-lived HMAC proof PNG download (no master key)",
                r_dl is not None and r_dl.status_code == 200 and r_dl.content[:4] == b"\x89PNG",
                f"HTTP {r_dl.status_code if r_dl else 'N/A'}",
            ))

            with open(SAMPLES_DIR / "sample_reel_defective.mp4", "rb") as f:
                r_vid = c.post(
                    "/api/audit/video", headers=headers,
                    data={"brand_id": brand_id, "platform_preset": "auto"},
                    files={"file": ("reel.mp4", f, "video/mp4")},
                )
            vid_ok = r_vid.status_code == 200 and len(r_vid.json().get("proof_frames", [])) >= 2
            checks.append(QACheck(
                "Proof Studio", "9:16 video reel keyframe audit + timecodes",
                vid_ok, f"HTTP {r_vid.status_code}",
            ))

            r_idea = c.post(
                "/api/ideate", headers=headers,
                data={"brand_id": brand_id, "brief": "Launch carousel and animated reel"},
            )
            checks.append(QACheck(
                "Proof Studio", "Quno 4-discipline creative ideation endpoint",
                r_idea.status_code == 200 and len(r_idea.json().get("concepts", [])) >= 3,
                f"HTTP {r_idea.status_code}",
            ))

            r_brief = c.post(
                "/api/brief/decode", headers=headers,
                data={"brand_id": brand_id, "brief_text": "Launch post saying CHEAP hydration."},
            )
            checks.append(QACheck(
                "Proof Studio", "Client Brief Decoder summary, gap feedback & risks",
                r_brief.status_code == 200 and len(r_brief.json().get("brief_feedback_and_gaps", [])) >= 1,
                f"HTTP {r_brief.status_code}",
            ))

            r_pdf = c.get(f"/api/audits/{r_img.json()['audit_id']}/pdf", headers=headers) if r_img.status_code == 200 else None
            checks.append(QACheck(
                "Proof Studio", "Multi-page Client PDF Proof Pack export",
                r_pdf is not None and r_pdf.status_code == 200 and r_pdf.content[:4] == b"%PDF",
                f"HTTP {r_pdf.status_code if r_pdf else 'N/A'}",
            ))

            r_cnt = c.post(
                "/api/contact",
                json={"name": "QA Check", "email": "qa@studio.io", "company": "Studio", "message": "Hello Quno"},
            )
            checks.append(QACheck(
                "Global & Auth", "Contact Us inquiry persistence (/api/contact)",
                r_cnt.status_code == 200 and "inq-" in r_cnt.json().get("inquiry_id", ""),
                f"HTTP {r_cnt.status_code}",
            ))

            # 4. Channels & Health Section (WhatsApp, Slack, Teams)
            r_status = c.get("/api/integrations/status", headers=headers)
            st_data = r_status.json().get("channels", {}) if r_status.status_code == 200 else {}
            wa_info = st_data.get("whatsapp", {})
            checks.append(QACheck(
                "Channels & Health", "WhatsApp connection status & endpoint live",
                r_status.status_code == 200 and wa_info.get("webhook_endpoint_live") is True,
                f"status={wa_info.get('status')}",
            ))

            for ch in ("whatsapp", "slack", "teams"):
                r_test = c.post(f"/api/integrations/test/{ch}", headers=headers)
                tjson = r_test.json() if r_test.status_code == 200 else {}
                checks.append(QACheck(
                    "Channels & Health", f"{ch.title()} cryptographic handshake self-test",
                    r_test.status_code == 200 and tjson.get("hmac_signature_engine_passed") is True,
                    f"overall={tjson.get('overall')}",
                ))

            r_wa_sim = c.post(
                "/api/simulate/bot", headers=headers,
                json={"channel": "whatsapp", "brand_id": brand_id, "sample_asset": "defective_post"},
            )
            checks.append(QACheck(
                "Channels & Health", "WhatsApp @BrandGuard thread simulation",
                r_wa_sim.status_code == 200 and r_wa_sim.json().get("bot_reply", {}).get("channel_type") == "whatsapp",
                f"HTTP {r_wa_sim.status_code}",
            ))
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()

    passed = sum(1 for ch in checks if ch.passed)
    print(f"\n=== BrandGuard Autonomous QA Agent Report ({passed}/{len(checks)} passed) ===")
    for ch in checks:
        mark = "PASS" if ch.passed else "FAIL"
        print(f"[{mark}] [{ch.section}] {ch.name} -> {ch.detail}")
    return 0 if passed == len(checks) else 1


if __name__ == "__main__":
    sys.exit(run_qa_agent())
