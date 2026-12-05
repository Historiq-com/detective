"""Private GPU equivalence probe; excluded from the normal application entrypoint."""
import asyncio
import io
import json
import time

from fastapi import UploadFile, File, Form
from PIL import Image
import app as service

app = service.app


@app.post("/performance/segment")
async def segment(image: UploadFile = File(...), payload: str = Form(...)):
    data = await image.read()
    if len(data) > service.MAX_IMAGE_BYTES:
        raise ValueError("Image exceeds benchmark byte limit")
    options = json.loads(payload)
    items, score, mask = service._parse_segment_payload_json(payload)
    def run():
        with Image.open(io.BytesIO(data)) as original:
            page = original.convert("RGB")
        started = time.perf_counter()
        results = service._segment_serialized(page, items, score_threshold=score,
            mask_threshold=mask, reuse_image_embeddings=bool(options.get("reuse", False)))
        inference_seconds = time.perf_counter() - started
        packed = service._pack_labeled_instances(items, results, include_context=False)
        page.close()
        return {"objects": packed, "inference_seconds": inference_seconds,
                "total_seconds": time.perf_counter() - started}
    return await asyncio.to_thread(run)
