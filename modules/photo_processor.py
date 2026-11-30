from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps

from schemas import EditPlan


def _polish_image(im: Image.Image) -> Image.Image:
    """Apply subtle natural color, contrast, and crispness enhancement."""
    im = ImageEnhance.Color(im).enhance(1.06)
    im = ImageEnhance.Contrast(im).enhance(1.04)
    im = im.filter(ImageFilter.UnsharpMask(radius=1.2, percent=65, threshold=3))
    return im


def _subject_smart_crop(
    im: Image.Image, target_w: int, target_h: int, subject_center: Tuple[float, float]
) -> Image.Image:
    """Crop image to target aspect ratio centered as closely as possible on subject_center."""
    w, h = im.size
    target_ratio = target_w / target_h
    src_ratio = w / h

    cx = subject_center[0] * w
    cy = subject_center[1] * h

    if src_ratio > target_ratio:
        crop_h = h
        crop_w = int(round(h * target_ratio))
    else:
        crop_w = w
        crop_h = int(round(w / target_ratio))

    left = int(round(cx - crop_w / 2))
    top = int(round(cy - crop_h / 2))
    left = max(0, min(w - crop_w, left))
    top = max(0, min(h - crop_h, top))

    cropped = im.crop((left, top, left + crop_w, top + crop_h))
    return cropped.resize((target_w, target_h), Image.Resampling.LANCZOS)


def _compose_ambient_glass_card(
    im: Image.Image, target_w: int, target_h: int, subject_center: Tuple[float, float]
) -> Image.Image:
    """
    When photo orientation mismatches target video (e.g. horizontal photo in 9:16 portrait),
    compose an ambient Gaussian-blurred backdrop + crisp shadow-framed foreground card
    so no part of the photo is awkwardly chopped off and no ugly black bars appear.
    """
    bg = _subject_smart_crop(im, target_w, target_h, subject_center)
    bg = bg.filter(ImageFilter.GaussianBlur(radius=38))
    bg = ImageEnhance.Brightness(bg).enhance(0.58)

    margin_x = int(target_w * 0.055)
    margin_y = int(target_h * 0.08)
    max_fg_w = target_w - 2 * margin_x
    max_fg_h = target_h - 2 * margin_y

    fg = im.copy()
    fg.thumbnail((max_fg_w, max_fg_h), Image.Resampling.LANCZOS)
    fw, fh = fg.size

    # Rounded corner mask
    radius = max(16, int(min(fw, fh) * 0.028))
    mask = Image.new("L", (fw, fh), 0)
    mask_draw = ImageDraw.Draw(mask)
    mask_draw.rounded_rectangle((0, 0, fw, fh), radius=radius, fill=255)

    # Subtle drop shadow
    shadow_pad = 24
    shadow = Image.new("RGBA", (fw + shadow_pad * 2, fh + shadow_pad * 2), (0, 0, 0, 0))
    sh_draw = ImageDraw.Draw(shadow)
    sh_draw.rounded_rectangle(
        (shadow_pad, shadow_pad + 8, shadow_pad + fw, shadow_pad + fh + 8),
        radius=radius,
        fill=(0, 0, 0, 135),
    )
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=14))

    canvas = bg.convert("RGBA")
    paste_x = (target_w - fw) // 2
    paste_y = (target_h - fh) // 2
    canvas.alpha_composite(shadow, (paste_x - shadow_pad, paste_y - shadow_pad))

    # Thin white Polaroid-style border
    border_layer = Image.new("RGBA", (fw + 8, fh + 8), (0, 0, 0, 0))
    b_draw = ImageDraw.Draw(border_layer)
    b_draw.rounded_rectangle(
        (0, 0, fw + 7, fh + 7), radius=radius + 3, fill=(255, 255, 255, 210)
    )
    canvas.alpha_composite(border_layer, (paste_x - 4, paste_y - 4))

    fg_rgba = fg.convert("RGBA")
    fg_rgba.putalpha(mask)
    canvas.alpha_composite(fg_rgba, (paste_x, paste_y))
    return canvas.convert("RGB")


def process_and_export_photos(
    plan: EditPlan, output_dir: Path, work_dir: Path
) -> EditPlan:
    """
    1. Export curated, color-polished high-resolution photos to `output/photos/`.
    2. Render aspect-ratio-matched canvases (smart crop or ambient glass card) for video rendering
       and social sharing in `output/photos/cards/`.
    """
    photos_out_dir = output_dir / "photos"
    cards_out_dir = photos_out_dir / "cards"
    canvas_work_dir = work_dir / "photo_canvases"

    photos_out_dir.mkdir(parents=True, exist_ok=True)
    cards_out_dir.mkdir(parents=True, exist_ok=True)
    canvas_work_dir.mkdir(parents=True, exist_ok=True)

    target_w, target_h = plan.target_resolution
    target_ratio = target_w / target_h

    canvas_by_id: Dict[str, str] = {}
    selected = sorted(
        [p for p in plan.curated_photos if p.keep], key=lambda x: x.score, reverse=True
    )

    for rank, photo in enumerate(selected, start=1):
        src_path = Path(photo.source_path)
        with Image.open(src_path) as raw_im:
            im = ImageOps.exif_transpose(raw_im).convert("RGB")
            polished = _polish_image(im)

            # 1) Save full-composition polished highlight photo
            clean_stem = "".join(
                ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in src_path.stem
            )
            curated_file = photos_out_dir / f"{rank:02d}_{clean_stem}_score{photo.score:.1f}.jpg"
            polished.save(curated_file, format="JPEG", quality=94)
            photo.exported_photo_path = str(curated_file.resolve())

            # 2) Build target-aspect canvas for both social card & smooth video Ken Burns
            w, h = polished.size
            src_ratio = w / h
            # If orientations match reasonably (within 1.45x ratio difference), smart-fill crop;
            # otherwise preserve entire image inside an ambient glass card!
            ratio_diff = max(src_ratio / target_ratio, target_ratio / src_ratio)
            if ratio_diff <= 1.45:
                framed = _subject_smart_crop(
                    polished, target_w, target_h, photo.subject_center
                )
            else:
                framed = _compose_ambient_glass_card(
                    polished, target_w, target_h, photo.subject_center
                )

            card_file = cards_out_dir / f"{rank:02d}_{clean_stem}_card.jpg"
            framed.save(card_file, format="JPEG", quality=94)

            work_canvas_file = canvas_work_dir / f"{photo.asset_id}_canvas.jpg"
            framed.save(work_canvas_file, format="JPEG", quality=95)

            photo.framed_canvas_path = str(work_canvas_file.resolve())
            canvas_by_id[photo.asset_id] = photo.framed_canvas_path

    for item in plan.timeline:
        if item.item_type == "photo" and item.ref_id in canvas_by_id:
            item.render_input_path = canvas_by_id[item.ref_id]

    return plan
