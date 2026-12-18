"""Cross-platform (macOS / Windows) Local Creative Exports Watcher for Quno.

Watches a designer's local export folder (e.g. ~/CreativeExports from Photoshop,
Illustrator, or Premiere Pro) and automatically runs Quno QA via Cloud Run
without modifying any original source files.

Usage:
  python scripts/watch_exports.py \
    --folder ~/CreativeExports \
    --brand-id brand-apexnova \
    --url https://brandguard-live-nfc4tcrgsa-el.a.run.app \
    --key <WORKSPACE_ACCESS_KEY>
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import httpx

ALLOWED_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".mp4", ".mov"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Quno Local Creative Export Watcher")
    parser.add_argument("--folder", default=str(Path.home() / "CreativeExports"))
    parser.add_argument("--brand-id", required=True)
    parser.add_argument("--url", default="https://brandguard-live-nfc4tcrgsa-el.a.run.app")
    parser.add_argument("--key", required=True)
    parser.add_argument("--interval", type=float, default=2.5)
    args = parser.parse_args()

    watch_dir = Path(args.folder).expanduser()
    watch_dir.mkdir(parents=True, exist_ok=True)
    seen: dict[Path, float] = {p: p.stat().st_mtime for p in watch_dir.iterdir() if p.is_file()}

    print(f"🛡️ Quno Watcher listening on {watch_dir} -> {args.url}")
    headers = {"X-Workspace-Key": args.key}

    with httpx.Client(base_url=args.url.rstrip("/"), timeout=90.0) as client:
        while True:
            for path in sorted(watch_dir.iterdir()):
                if not path.is_file() or path.suffix.lower() not in ALLOWED_EXTS:
                    continue
                mtime = path.stat().st_mtime
                if seen.get(path) == mtime:
                    continue
                seen[path] = mtime
                is_video = path.suffix.lower() in {".mp4", ".mov"}
                endpoint = "/api/audit/video" if is_video else "/api/audit/image"
                mime = "video/mp4" if is_video else "image/png"
                print(f"\n🔍 Checking new export: {path.name}…")
                with open(path, "rb") as fh:
                    resp = client.post(
                        endpoint,
                        headers=headers,
                        data={"brand_id": args.brand_id, "platform_preset": "auto"},
                        files={"file": (path.name, fh, mime)},
                    )
                if resp.status_code == 200:
                    rep = resp.json()
                    s = rep["summary"]
                    print(f"✅ {s['approval_status']} ({s['score_pct']}%) | FIX={s['fix_count']} WARN={s['warn_count']}")
                    for f in rep["findings"]:
                        if f["severity"] != "PASS":
                            print(f"   #{f['id']} [{f['severity']}] {f['title']} -> {f['suggested_fix']}")
                else:
                    print(f"❌ QA error HTTP {resp.status_code}: {resp.text[:200]}")
            time.sleep(args.interval)


if __name__ == "__main__":
    main()
