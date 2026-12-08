"""Vision-assisted extraction and image preparation for scanned invoices, receipts and PDFs."""

from __future__ import annotations

import base64
import io
import json
import logging
import re
from typing import TYPE_CHECKING, Any

from ..errors import AppError
from ..files.limits import open_image
from ..llm.base import ChatMessage, ImageInput, complete

if TYPE_CHECKING:
    from ..app import Engine

log = logging.getLogger("desk.knowledge.vision")

MAX_VISION_DIM = 2048
MAX_VISION_PAGES = 6

VISION_PROMPT = """Transcribe every visible text element, table, number, date, tax rate, and currency from this document image faithfully. Do not guess or calculate missing numbers.

Respond with a single JSON object (no markdown fences) with these keys:
- "text": full verbatim transcription of the document preserving lines and tables
- "is_invoice": boolean
- "fields": object with keys "supplier_name", "supplier_tax_id", "invoice_number", "invoice_date" (YYYY-MM-DD), "due_date" (YYYY-MM-DD), "currency", "net" (number or null), "tax" (number or null), "total" (number or null), "tax_rate" (number or null), "payment_method", "purchase_order", and "lines" (list of objects with "description", "quantity", "unit_price", "amount")
"""


def prepare_image(data: bytes, *, max_dim: int = MAX_VISION_DIM) -> ImageInput:
    """Normalises and resizes raster image bytes into a bounded JPEG/PNG ImageInput."""
    with open_image(data) as im:
        im.load()
        has_alpha = im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info)
        frame = im.convert("RGBA" if has_alpha else "RGB")
        if max(frame.size) > max_dim:
            scale = max_dim / max(frame.size)
            frame = frame.resize((max(1, int(frame.width * scale)), max(1, int(frame.height * scale))))
        buf = io.BytesIO()
        if has_alpha:
            frame.save(buf, format="PNG", optimize=True)
            mime = "image/png"
        else:
            frame.save(buf, format="JPEG", quality=88, optimize=True)
            mime = "image/jpeg"
    return ImageInput(mime_type=mime, data_b64=base64.b64encode(buf.getvalue()).decode("ascii"))


def pdf_images_for_vision(data: bytes, *, max_pages: int = MAX_VISION_PAGES) -> list[tuple[int, list[ImageInput]]]:
    """Extracts embedded page images from a scanned PDF as ImageInput lists per page."""
    from . import ocr

    pages: list[tuple[int, list[ImageInput]]] = []
    for page_no, raw_imgs in enumerate(ocr.pdf_page_images(data)[:max_pages], start=1):
        prepared: list[ImageInput] = []
        for raw in raw_imgs[:2]:
            try:
                prepared.append(prepare_image(raw))
            except ValueError:
                continue
        if prepared:
            pages.append((page_no, prepared))
    return pages


def _parse_json_reply(raw: str) -> dict[str, Any] | None:
    cleaned = raw.strip()
    m = re.search(r"```(?:json)?\\s*(\\{.*\\})\\s*```", cleaned, re.DOTALL)
    if m:
        cleaned = m.group(1)
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def resolve_vision_model(engine: Engine, workspace: dict[str, Any]) -> tuple[str, str] | None:
    """Returns (provider_id, model_name) for vision extraction when configured, else None."""
    from ..llm.registry import resolve_choice

    pid = workspace.get("utility_provider_id") or workspace.get("default_provider_id")
    mdl = workspace.get("utility_model") if workspace.get("utility_provider_id") else workspace.get("default_model")
    try:
        return resolve_choice(engine, workspace, pid, mdl)
    except AppError:
        return None


async def extract_images_with_vision(
    engine: Engine,
    workspace: dict[str, Any],
    pages: list[tuple[int, list[ImageInput]]],
) -> tuple[list[tuple[int, str]], dict[str, Any] | None]:
    """Runs vision transcription + structured invoice extraction across pages.

    Returns ``(page_texts, extracted_invoice)`` where ``page_texts`` is ``[(page_no, text), ...]``.
    Raises ``AppError`` if the provider refuses images or fails, allowing callers to fall back to OCR.
    """
    from ..llm.registry import build_model

    choice = resolve_vision_model(engine, workspace)
    if choice is None:
        return [], None
    pid, model_name = choice
    model = build_model(engine, workspace["id"], pid, model_name)

    page_texts: list[tuple[int, str]] = []
    invoice_data: dict[str, Any] | None = None
    for page_no, imgs in pages:
        if not imgs:
            continue
        res = await complete(
            model,
            [ChatMessage("user", VISION_PROMPT, images=imgs)],
            max_tokens=2048,
        )
        engine.record_usage(workspace["id"], pid, model_name, res.usage, "vision_extract")
        parsed = _parse_json_reply(res.text)
        if parsed and isinstance(parsed.get("text"), str) and parsed["text"].strip():
            page_texts.append((page_no, parsed["text"].strip()))
            if parsed.get("is_invoice") and isinstance(parsed.get("fields"), dict) and invoice_data is None:
                invoice_data = parsed["fields"]
        elif res.text.strip():
            page_texts.append((page_no, res.text.strip()))
    return page_texts, invoice_data
