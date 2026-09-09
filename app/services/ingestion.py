"""Ingestion: turn raw PDFs/images into (text_chunk, image_path, metadata) records
ready for embedding."""

import os
import uuid
from dataclasses import dataclass, field
from typing import List

import fitz  # PyMuPDF
from PIL import Image


@dataclass
class Chunk:
    id: str
    text: str
    image_path: str  # "" if this chunk has no associated image
    source: str
    page: int = 0


def _extract_pdf(path: str, image_out_dir: str) -> List[Chunk]:
    chunks: List[Chunk] = []
    doc = fitz.open(path)
    for page_index in range(len(doc)):
        page = doc[page_index]
        text = page.get_text().strip()

        # Extract embedded images for this page so the VLM can look at
        # figures/tables, not just text.
        image_paths = []
        for img_index, img in enumerate(page.get_images(full=True)):
            xref = img[0]
            base_image = doc.extract_image(xref)
            img_bytes = base_image["image"]
            ext = base_image["ext"]
            out_name = f"{uuid.uuid4().hex}_{page_index}_{img_index}.{ext}"
            out_path = os.path.join(image_out_dir, out_name)
            with open(out_path, "wb") as f:
                f.write(img_bytes)
            image_paths.append(out_path)

        if text:
            chunks.append(
                Chunk(
                    id=uuid.uuid4().hex,
                    text=text,
                    image_path=image_paths[0] if image_paths else "",
                    source=os.path.basename(path),
                    page=page_index,
                )
            )
        # Any additional images on the page get their own chunk too, so
        # image-only retrieval still works.
        for extra_img in image_paths[1:]:
            chunks.append(
                Chunk(
                    id=uuid.uuid4().hex,
                    text=f"[Figure from page {page_index} of {os.path.basename(path)}]",
                    image_path=extra_img,
                    source=os.path.basename(path),
                    page=page_index,
                )
            )
    return chunks


def _extract_image_file(path: str) -> List[Chunk]:
    # Validate it opens as an image; keep original file in place.
    Image.open(path).convert("RGB")
    return [
        Chunk(
            id=uuid.uuid4().hex,
            text=f"[Standalone image: {os.path.basename(path)}]",
            image_path=path,
            source=os.path.basename(path),
        )
    ]


def process_folder(data_dir: str, image_out_dir: str) -> List[Chunk]:
    os.makedirs(image_out_dir, exist_ok=True)
    all_chunks: List[Chunk] = []
    for fname in sorted(os.listdir(data_dir)):
        fpath = os.path.join(data_dir, fname)
        if not os.path.isfile(fpath):
            continue
        lower = fname.lower()
        try:
            if lower.endswith(".pdf"):
                all_chunks.extend(_extract_pdf(fpath, image_out_dir))
            elif lower.endswith((".png", ".jpg", ".jpeg", ".webp")):
                all_chunks.extend(_extract_image_file(fpath))
        except Exception as exc:  # keep ingestion resilient to one bad file
            print(f"[ingestion] skipped {fname}: {exc}")
    return all_chunks
