"""Generates deterministic sample Brand Guideline PDF, static creatives, and 9:16 video reel."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = Path(__file__).resolve().parent


def _font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ):
        if Path(candidate).exists():
            try:
                return ImageFont.truetype(candidate, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def generate_brand_pdf(dest: Path) -> None:
    """Creates a clean single-page PDF brand book using Pillow PDF export."""
    img = Image.new("RGB", (1240, 1754), (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.rectangle([(0, 0), (1240, 180)], fill=(26, 35, 126))
    d.text((60, 58), "APEX NOVA BEVERAGE — BRAND GUIDELINE BOOK", font=_font(38), fill=(255, 255, 255))

    lines = [
        ("1. Approved Color Palette", 240, 30, (26, 35, 126)),
        ("   Primary Hex: #1A237E (Deep Navy), #FF6F00 (Solar Orange), #FFFFFF (Pure White)", 295, 22, (30, 41, 59)),
        ("   Secondary Hex: #0F172A (Slate Ink), #F8FAFC (Soft Ice)", 335, 22, (30, 41, 59)),
        ("2. Approved Typography", 410, 30, (26, 35, 126)),
        ("   Headlines: Montserrat | Body & Captions: Inter", 465, 22, (30, 41, 59)),
        ("3. Logo & Safe-Zone Geometry", 540, 30, (26, 35, 126)),
        ("   Minimum 6% edge safe-zone margin on all static and motion adaptations.", 595, 22, (30, 41, 59)),
        ("   Minimum WCAG text contrast ratio: 4.5:1.", 635, 22, (30, 41, 59)),
        ("4. Mandatory Copy & Forbidden Terms", 710, 30, (26, 35, 126)),
        ("   Required Disclaimer: *Terms apply. Drink responsibly.", 765, 22, (30, 41, 59)),
        ("   Forbidden Words: CHEAP, GUARANTEED CURE", 805, 22, (30, 41, 59)),
    ]
    for txt, y, sz, col in lines:
        d.text((60, y), txt, font=_font(sz), fill=col)
    img.save(dest, "PDF", resolution=150.0)


def generate_defective_post(dest: Path) -> None:
    """1080x1080 creative with intentional off-brand color, edge intrusion, low contrast, and typo."""
    img = Image.new("RGB", (1080, 1080), (26, 35, 126))  # Compliant navy base
    d = ImageDraw.Draw(img)

    # Defect 1: Off-brand neon pink strip (#FF1493)
    d.rectangle([(90, 260), (990, 460)], fill=(255, 20, 147))
    d.text((130, 325), "LIMTIED TIME CHEAP OFER!", font=_font(44), fill=(255, 255, 255))

    # Defect 2: Logo intruding into top-left 6% safe zone (starts at x=8, y=10)
    d.rectangle([(8, 10), (230, 74)], fill=(255, 111, 0))
    d.text((20, 26), "APEX NOVA", font=_font(28), fill=(255, 255, 255))

    # Defect 3: Low-contrast pale text on soft gray box
    d.rectangle([(120, 560), (960, 740)], fill=(210, 215, 225))
    d.text((160, 625), "Zero sugar hydration for late studio nights", font=_font(32), fill=(175, 182, 195))

    # Compliant CTA button (#FF6F00 with crisp white text)
    d.rounded_rectangle([(320, 820), (760, 910)], radius=18, fill=(255, 111, 0))
    d.text((405, 845), "ORDER NOW", font=_font(36), fill=(255, 255, 255))
    img.save(dest, "PNG")


def generate_compliant_post(dest: Path) -> None:
    """1080x1080 clean compliant creative."""
    img = Image.new("RGB", (1080, 1080), (26, 35, 126))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([(96, 96), (340, 166)], radius=12, fill=(255, 111, 0))
    d.text((124, 114), "APEX NOVA", font=_font(30), fill=(15, 23, 42))

    d.text((96, 300), "PURE CITRUS ENERGY", font=_font(58), fill=(255, 255, 255))
    d.text((96, 390), "Crafted for bold creative sprints.", font=_font(32), fill=(248, 250, 252))

    d.rounded_rectangle([(96, 560), (500, 650)], radius=16, fill=(255, 111, 0))
    d.text((150, 586), "SHOP LAUNCH", font=_font(34), fill=(15, 23, 42))

    d.text((96, 955), "*Terms apply. Drink responsibly.", font=_font(22), fill=(248, 250, 252))
    img.save(dest, "PNG")


def generate_defective_reel(dest: Path) -> None:
    """4-second 720x1280 9:16 MP4 reel with clean intro, Reels UI overlap mid-clip, and clean outro."""
    w, h, fps = 720, 1280, 12
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(dest), fourcc, fps, (w, h))
    try:
        for frame_i in range(fps * 4):
            sec = frame_i / fps
            img = Image.new("RGB", (w, h), (26, 35, 126))
            d = ImageDraw.Draw(img)
            # Clean logo inside safe zone
            d.rounded_rectangle([(64, 96), (290, 158)], radius=10, fill=(255, 111, 0))
            d.text((86, 112), "APEX NOVA", font=_font(26), fill=(255, 255, 255))

            if sec < 1.2:
                d.text((70, 520), "FUEL YOUR STUDIO", font=_font(48), fill=(255, 255, 255))
            elif sec < 2.8:
                # Off-brand lime banner + caption inside bottom 20% Reels UI clash zone
                d.rectangle([(40, 450), (680, 620)], fill=(50, 205, 50))
                d.text((75, 510), "NO MORE BORING DRINKS!", font=_font(36), fill=(15, 23, 42))
                d.rectangle([(24, 1080), (696, 1210)], fill=(255, 255, 255))
                d.text((40, 1120), "SUBTITLE CLASHES WITH REELS UI", font=_font(28), fill=(26, 35, 126))
            else:
                d.text((80, 540), "AVAILABLE NOW", font=_font(52), fill=(255, 255, 255))
                d.text((80, 920), "*Terms apply. Drink responsibly.", font=_font(24), fill=(248, 250, 252))

            bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
            writer.write(bgr)
    finally:
        writer.release()


def generate_all() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    generate_brand_pdf(OUT_DIR / "sample_brand_guideline.pdf")
    generate_defective_post(OUT_DIR / "sample_creative_defective.png")
    generate_compliant_post(OUT_DIR / "sample_creative_compliant.png")
    generate_defective_reel(OUT_DIR / "sample_reel_defective.mp4")


if __name__ == "__main__":
    generate_all()
    print(f"Generated sample assets in {OUT_DIR}")
