"""
MultiFinRAG: Multimodal retrieval channel for financial documents.

Extracts and describes charts, figures, and images embedded in PDF pages
using PyMuPDF (fitz) for image extraction and an LLM vision model for
captioning. The captions become searchable text that feeds into BM25
and the knowledge graph — bridging the gap between visual content and
the existing text-based retrieval pipeline.

Pipeline:
  1. PyMuPDF extracts embedded images from each PDF page.
  2. Images are filtered by size (skip tiny logos/icons).
  3. Each qualifying image is captioned via LLM vision (base64).
  4. Captions are stored per-page alongside text and tables.
  5. At query time, captions participate in BM25 search and
     are injected into the LLM context when their page is selected.
"""

import base64
import io
import json
import logging
import os
import re
from typing import Optional

logger = logging.getLogger(__name__)

try:
    import fitz  # PyMuPDF
    _HAS_FITZ = True
except ImportError:
    _HAS_FITZ = False
    logger.warning("PyMuPDF (fitz) not installed. Install with: pip install pymupdf")

try:
    from PIL import Image
    _HAS_PIL = True
except ImportError:
    _HAS_PIL = False


# ── Configuration ────────────────────────────────────────────────────────────

MIN_IMAGE_WIDTH = 100       # px — skip icons/logos smaller than this
MIN_IMAGE_HEIGHT = 80       # px
MIN_IMAGE_AREA = 15_000     # px² — skip tiny decorative images
MAX_IMAGES_PER_PAGE = 5     # safety cap
SUPPORTED_FORMATS = {"png", "jpeg", "jpg", "webp"}


# ── Image extraction ────────────────────────────────────────────────────────

def extract_images_from_pdf(pdf_path: str) -> list[dict]:
    """
    Extract qualifying images from every page of a PDF.

    Returns list of:
      {
        "page_num": int,
        "image_index": int,
        "width": int, "height": int,
        "image_bytes": bytes,         # raw image data (PNG/JPEG)
        "mime_type": str,
        "bbox": [x0, y0, x1, y1],    # position on page
      }
    """
    if not _HAS_FITZ:
        raise ImportError("PyMuPDF is required for image extraction. Run: pip install pymupdf")

    images = []
    doc = fitz.open(pdf_path)

    for page_num in range(len(doc)):
        page = doc[page_num]
        image_list = page.get_images(full=True)
        page_images = 0

        for img_idx, img_info in enumerate(image_list):
            if page_images >= MAX_IMAGES_PER_PAGE:
                break

            xref = img_info[0]
            try:
                base_image = doc.extract_image(xref)
            except Exception:
                continue

            if not base_image or not base_image.get("image"):
                continue

            width = base_image.get("width", 0)
            height = base_image.get("height", 0)
            ext = base_image.get("ext", "").lower()

            # Filter: skip small icons, logos, line art
            if width < MIN_IMAGE_WIDTH or height < MIN_IMAGE_HEIGHT:
                continue
            if width * height < MIN_IMAGE_AREA:
                continue
            if ext not in SUPPORTED_FORMATS:
                # Try to convert via PIL
                if _HAS_PIL:
                    try:
                        pil_img = Image.open(io.BytesIO(base_image["image"]))
                        buf = io.BytesIO()
                        pil_img.save(buf, format="PNG")
                        base_image["image"] = buf.getvalue()
                        ext = "png"
                    except Exception:
                        continue
                else:
                    continue

            mime = f"image/{'jpeg' if ext in ('jpg', 'jpeg') else ext}"

            # Try to get bounding box from image references on page
            bbox = _get_image_bbox(page, xref)

            images.append({
                "page_num": page_num + 1,  # 1-indexed
                "image_index": img_idx,
                "width": width,
                "height": height,
                "image_bytes": base_image["image"],
                "mime_type": mime,
                "bbox": bbox,
            })
            page_images += 1

    doc.close()
    logger.info(f"Extracted {len(images)} qualifying images from {pdf_path}")
    return images


def _get_image_bbox(page, xref: int) -> list:
    """Try to determine where an image sits on the page."""
    try:
        for img_ref in page.get_image_info(xrefs=True):
            if img_ref.get("xref") == xref:
                bbox = img_ref.get("bbox")
                if bbox:
                    return list(bbox)
    except Exception:
        pass
    return []


# ── Image captioning via LLM vision ─────────────────────────────────────────

def caption_image(image_bytes: bytes, mime_type: str, model: str,
                  page_num: int = 0) -> str:
    """
    Send an image to an LLM vision model and get a financial-context caption.

    Uses litellm's vision message format (base64 inline image).
    """
    from .llm import llm_completion

    b64 = base64.b64encode(image_bytes).decode("utf-8")
    data_uri = f"data:{mime_type};base64,{b64}"

    prompt_messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": (
                        "This image is from a financial SEC filing (10-K/10-Q). "
                        "Describe what the chart or figure shows in detail. Include:\n"
                        "- Chart type (bar, line, pie, etc.)\n"
                        "- Axis labels, legend entries\n"
                        "- Key data points, trends, and numbers visible\n"
                        "- Time periods covered\n"
                        "- The main financial insight conveyed\n"
                        "Be factual and specific. If you see exact numbers, state them."
                    ),
                },
                {
                    "type": "image_url",
                    "image_url": {"url": data_uri},
                },
            ],
        }
    ]

    try:
        import litellm
        response = litellm.completion(
            model=model,
            messages=prompt_messages,
            max_tokens=500,
            temperature=0,
        )
        caption = response.choices[0].message.content.strip()
        logger.info(f"Captioned image on page {page_num}: {caption[:80]}...")
        return caption
    except Exception as e:
        logger.warning(f"Vision captioning failed for page {page_num}: {e}")
        return f"[Image on page {page_num}: captioning unavailable]"


# ── Multimodal extraction pipeline ──────────────────────────────────────────

def extract_multimodal(
    pdf_path: str,
    vision_model: str = None,
    save_images: bool = False,
    output_dir: str = None,
) -> dict:
    """
    Full multimodal extraction: images → captions → structured result.

    Args:
        pdf_path: Path to PDF
        vision_model: LLM model with vision support (e.g. "gpt-4o", "gemini/gemini-pro-vision").
                      If None, images are extracted but not captioned.
        save_images: If True, save extracted images to disk.
        output_dir: Directory for saved images.

    Returns:
        {
          "images": [
            {
              "page_num": 5,
              "image_index": 0,
              "width": 800, "height": 400,
              "caption": "Bar chart showing revenue growth from $10B in 2020 to $14B in 2023...",
              "bbox": [...],
              "image_path": "path/to/saved.png" (if save_images)
            }
          ],
          "page_captions": {5: ["caption1", ...], 12: ["caption2", ...]},
          "total_images": 8,
          "captioned": 8
        }
    """
    raw_images = extract_images_from_pdf(pdf_path)

    result = {
        "images": [],
        "page_captions": {},
        "total_images": len(raw_images),
        "captioned": 0,
    }

    if save_images and output_dir:
        os.makedirs(output_dir, exist_ok=True)

    for img in raw_images:
        entry = {
            "page_num": img["page_num"],
            "image_index": img["image_index"],
            "width": img["width"],
            "height": img["height"],
            "bbox": img["bbox"],
            "caption": "",
        }

        # Save image to disk if requested
        if save_images and output_dir:
            ext = "png" if "png" in img["mime_type"] else "jpg"
            fname = f"page{img['page_num']}_img{img['image_index']}.{ext}"
            fpath = os.path.join(output_dir, fname)
            with open(fpath, "wb") as f:
                f.write(img["image_bytes"])
            entry["image_path"] = fpath

        # Caption via vision LLM
        if vision_model:
            caption = caption_image(
                img["image_bytes"], img["mime_type"],
                vision_model, img["page_num"],
            )
            entry["caption"] = caption
            result["captioned"] += 1
        else:
            entry["caption"] = f"[Uncaptioned image on page {img['page_num']}: {img['width']}x{img['height']}px]"

        result["images"].append(entry)

        # Index captions by page
        pnum = img["page_num"]
        if pnum not in result["page_captions"]:
            result["page_captions"][pnum] = []
        result["page_captions"][pnum].append(entry["caption"])

    return result


# ── Serialisation (no raw bytes — captions only) ────────────────────────────

def save_multimodal(data: dict, path: str):
    """Save multimodal results (captions, not raw images) to JSON."""
    # Strip image_bytes if somehow present
    clean = {
        "images": [
            {k: v for k, v in img.items() if k != "image_bytes"}
            for img in data.get("images", [])
        ],
        "page_captions": data.get("page_captions", {}),
        "total_images": data.get("total_images", 0),
        "captioned": data.get("captioned", 0),
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(clean, f, indent=2, ensure_ascii=False)


def load_multimodal(path: str) -> dict:
    """Load saved multimodal results."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ── Integration helpers ──────────────────────────────────────────────────────

def inject_captions_into_extraction(extraction: dict, multimodal: dict) -> dict:
    """
    Merge image captions into the extraction result so they appear as
    page-level content alongside text and tables.

    Captions are appended to each page's text as a "[Visual Content]" block.
    This means BM25 will index them and the retriever will include them
    in context when the page is selected.
    """
    caption_map = multimodal.get("page_captions", {})

    for page in extraction.get("pages", []):
        pnum = page["page_num"]
        # page_captions keys may be strings after JSON round-trip
        captions = caption_map.get(pnum) or caption_map.get(str(pnum))
        if captions:
            visual_block = "\n\n[Visual Content on this page]\n" + "\n".join(
                f"- {cap}" for cap in captions
            )
            page["text"] = (page.get("text", "") + visual_block).strip()
            page["has_visual_content"] = True

    return extraction


def get_visual_context(multimodal: dict, page_nums: list[int]) -> str:
    """
    Build a visual context string for selected pages to inject into LLM prompt.
    """
    caption_map = multimodal.get("page_captions", {})
    parts = []
    for p in sorted(page_nums):
        captions = caption_map.get(p) or caption_map.get(str(p))
        if captions:
            parts.append(f"[Visual content on page {p}]")
            for cap in captions:
                parts.append(f"  {cap}")
    return "\n".join(parts) if parts else ""
