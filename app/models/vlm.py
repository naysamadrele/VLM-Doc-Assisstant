"""
Pluggable Vision-Language Model client.

Two providers are supported:
- "anthropic": calls Claude's vision API. Zero local compute, good for
  demoing the RAG pipeline on a laptop.
- "local_hf": loads a local model (e.g. Qwen2-VL) via transformers. This is
  the path you'd use if you actually fine-tune (e.g. with LoRA) and want to
  show that on your resume. Requires a GPU for reasonable latency.
"""

import base64
from abc import ABC, abstractmethod
from typing import List, Optional

from app.config import settings


class BaseVLM(ABC):
    @abstractmethod
    def answer(self, question: str, context_text: str, image_paths: List[str]) -> str:
        """Generate a grounded answer given retrieved context and images."""
        raise NotImplementedError


class AnthropicVLM(BaseVLM):
    def __init__(self):
        import anthropic  # local import keeps base install light

        if not settings.anthropic_api_key:
            raise ValueError(
                "ANTHROPIC_API_KEY is not set. Add it to your .env file."
            )
        self.client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
        self.model = settings.anthropic_model

    @staticmethod
    def _encode_image(path: str) -> Optional[dict]:
        try:
            with open(path, "rb") as f:
                data = base64.standard_b64encode(f.read()).decode("utf-8")
            media_type = "image/png" if path.lower().endswith("png") else "image/jpeg"
            return {
                "type": "image",
                "source": {"type": "base64", "media_type": media_type, "data": data},
            }
        except FileNotFoundError:
            return None

    def answer(self, question: str, context_text: str, image_paths: List[str]) -> str:
        content = []
        for path in image_paths:
            block = self._encode_image(path)
            if block:
                content.append(block)

        prompt = (
            "You are a document/image analysis assistant. Use ONLY the "
            "retrieved context and images below to answer the question. "
            "If the answer isn't supported by the context, say so.\n\n"
            f"Retrieved context:\n{context_text}\n\nQuestion: {question}"
        )
        content.append({"type": "text", "text": prompt})

        response = self.client.messages.create(
            model=self.model,
            max_tokens=500,
            messages=[{"role": "user", "content": content}],
        )
        return "".join(block.text for block in response.content if block.type == "text")


class LocalHFVLM(BaseVLM):
    """Local Qwen2-VL inference. Loaded lazily so the base app doesn't
    require torch/transformers unless this provider is actually selected."""

    def __init__(self):
        from transformers import AutoModelForVision2Seq, AutoProcessor
        import torch

        self.torch = torch
        model_id = settings.local_vlm_model_id
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForVision2Seq.from_pretrained(
            model_id,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto",
        )

    def answer(self, question: str, context_text: str, image_paths: List[str]) -> str:
        from PIL import Image

        images = [Image.open(p).convert("RGB") for p in image_paths if p]
        prompt = (
            f"Context:\n{context_text}\n\nQuestion: {question}\nAnswer concisely, "
            f"grounded only in the context and images."
        )
        inputs = self.processor(text=prompt, images=images or None, return_tensors="pt").to(
            self.model.device
        )
        output_ids = self.model.generate(**inputs, max_new_tokens=300)
        return self.processor.batch_decode(output_ids, skip_special_tokens=True)[0]


def get_vlm_client() -> BaseVLM:
    if settings.vlm_provider == "local_hf":
        return LocalHFVLM()
    return AnthropicVLM()
