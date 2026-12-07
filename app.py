# app.py
import os, io, json, base64, logging, threading
import asyncio
import time
from sam_inference import infer_prompts
from visual_runtime import VisualRuntime
import sam_residency
from segment_contract import Item, parse_single_category, parse_categories
from model_artifacts import load_manifest, ensure_artifacts
from mask_transfer import ENCODING as PACKED_MASK_ENCODING, pack_mask
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Iterable

import numpy as np
from PIL import Image
import torch
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import JSONResponse, PlainTextResponse

# --- Gemini 3 Pro via Vertex AI (service account / ADC) ---
from google import genai
from google.genai.types import GenerateContentConfig, Part
from google.cloud import storage

# --- Meta SAM 3 (detection + segmentation) ---
from transformers import Sam3Model, Sam3Processor

logger = logging.getLogger("uvicorn.error")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SAM3_DTYPE = torch.float16 if torch.cuda.is_available() else torch.float32

# Project/location for Vertex AI
PROJECT  = os.getenv("GOOGLE_CLOUD_PROJECT", "vlgo-site-567f8")
# Gemini 3 lives in the global multi-region; keep this fixed for simplicity.
LOCATION = "global"
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3-flash-preview")

# SAM 3 model storage
SAM3_LOCAL_PATH = os.getenv("SAM3_LOCAL_PATH", "/app/sam3")
SAM3_LOCAL_FALLBACK = "/Users/dserrentino/sam3"
SAM3_GCS_URI = os.getenv("SAM3_GCS_URI", "gs://historiq-sam3")
SAM3_ARTIFACT_MANIFEST = os.getenv("SAM3_ARTIFACT_MANIFEST", str(Path(__file__).with_name("model-artifacts.json")))
SAM3_SCORE_THRESH = float(os.getenv("SAM3_SCORE_THRESH", "0.5"))
SAM3_MASK_THRESH = float(os.getenv("SAM3_MASK_THRESH", "0.5"))
MAX_SEGMENT_OBJECTS = int(os.getenv("MAX_SEGMENT_OBJECTS", "128"))
MAX_IMAGE_BYTES = 50 * 1024 * 1024  # 50MB
SAM3_REUSE_IMAGE_EMBEDDINGS = os.getenv("SAM3_REUSE_IMAGE_EMBEDDINGS", "false").lower() == "true"
_gpu_inference_lock = threading.Lock()
_visual_runtime = VisualRuntime()

@dataclass
class Instance:
    score: float
    bbox: Tuple[float, float, float, float]  # [x0,y0,x1,y1]
    mask: Optional[np.ndarray] = None

app = FastAPI(title="Gemini 3 + SAM 3 (Meta) inference API", version="2.0")

# ---------------- Utilities ----------------
def mask_to_png_b64(mask_bool: np.ndarray) -> str:
    """Encode a boolean mask as transparent PNG (alpha channel) → base64."""
    h, w = mask_bool.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[..., 3] = (mask_bool.astype(np.uint8) * 255)
    im = Image.fromarray(rgba, mode="RGBA")
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")

# ---------------- Storage helpers ----------------
def _parse_gs_uri(uri: str) -> Tuple[str, str]:
    if not uri.startswith("gs://"):
        raise ValueError(f"Expected gs:// URI, got: {uri}")
    no_scheme = uri[len("gs://"):]
    parts = no_scheme.split("/", 1)
    bucket = parts[0]
    prefix = parts[1] if len(parts) > 1 else ""
    return bucket, prefix.rstrip("/")

def _download_gcs_directory(uri: str, dest_dir: Path) -> None:
    """Download only the pinned HF artifacts, with atomic integrity checks."""
    bucket_name, prefix = _parse_gs_uri(uri)
    client = storage.Client()
    bucket = client.bucket(bucket_name)
    def fetch(name, target):
        key = f"{prefix}/{name}" if prefix else name
        blob = bucket.blob(key)
        blob.reload(timeout=30)
        blob.download_to_filename(target, if_generation_match=blob.generation, timeout=300)
    count = ensure_artifacts(dest_dir, load_manifest(SAM3_ARTIFACT_MANIFEST), fetch=fetch)
    logger.info("SAM_PERF stage=artifact_download bytes=%d", count)

def _ensure_sam3_weights() -> Path:
    """Return a path with SAM3 weights, downloading from GCS if needed."""
    candidates: Iterable[Path] = [
        Path(SAM3_LOCAL_PATH),
        Path(SAM3_LOCAL_FALLBACK),
    ]
    for cand in candidates:
        if cand.exists() and (cand / "model.safetensors").exists():
            # A partial local directory must not bypass the required-file checks.
            ensure_artifacts(cand, load_manifest(SAM3_ARTIFACT_MANIFEST))
            return cand

    dest = Path(SAM3_LOCAL_PATH)
    if SAM3_GCS_URI:
        _download_gcs_directory(SAM3_GCS_URI, dest)
        return dest
    raise FileNotFoundError("SAM3 weights not found locally and no GCS URI provided")


def _load_sam3_if_needed():
    """Lazy-load SAM3 once, thread-safe."""
    with app.state._sam3_lock:
        if sam_residency.restore(app.state, device=DEVICE, dtype=SAM3_DTYPE):
            return
        
        try:
            started = time.perf_counter()
            sam3_path = _ensure_sam3_weights()
            artifacts_seconds = time.perf_counter() - started
            logger.info(f"[SAM3] Loading model from {sam3_path} on {DEVICE} (dtype={SAM3_DTYPE})")
            
            # Load model to CPU first
            model = Sam3Model.from_pretrained(
                str(sam3_path),
                torch_dtype=torch.float32,  # Load as float32 first
                low_cpu_mem_usage=True,
            )
            
            # Explicitly move to device and convert dtype
            if DEVICE == "cuda":
                model = model.to(device="cuda", dtype=SAM3_DTYPE)
            else:
                model = model.to(dtype=SAM3_DTYPE)
            
            model.eval()
            app.state.sam3_model = model
            app.state.sam3_processor = Sam3Processor.from_pretrained(str(sam3_path))
            app.state.sam3_path = str(sam3_path)
            app.state.sam3_ready = True
            logger.info("SAM_PERF stage=model_load artifact_seconds=%.3f total_seconds=%.3f",
                         artifacts_seconds, time.perf_counter() - started)
            logger.info(f"[SAM3] Model loaded successfully on {DEVICE}")
        except Exception as e:
            logging.error(f"[SAM3] Failed to load model: {e}")
            raise RuntimeError(f"Failed to load SAM3 model: {e}") from e

# ---------------- Startup: load models ----------------
@app.on_event("startup")
def _load_models():
    # Gemini via Vertex AI using service account / ADC
    app.state.gemini = genai.Client(
        vertexai=True,
        project=PROJECT,
        location=LOCATION,
    )

    # Lazy-load SAM3 on first request to keep startup fast
    app.state.sam3_model = None
    app.state.sam3_processor = None
    app.state.sam3_path = None
    app.state.sam3_ready = False
    app.state._sam3_lock = threading.Lock()

@app.get("/healthz")
def healthz():
    return PlainTextResponse("ok", 200)


@app.get("/readyz")
def readyz():
    """Inference readiness; liveness remains cheap and never starts a GPU."""
    ready = bool(getattr(app.state, "sam3_ready", False))
    return JSONResponse({"ready": ready}, status_code=200 if ready else 503)


@app.get('/visual-readyz')
def visual_readyz():
    marker = os.getenv('VISUAL_ENGINE_READY_FILE')
    ready = _visual_runtime.enabled and bool(marker) and Path(marker).is_file()
    return JSONResponse({'ready': ready}, status_code=200 if ready else 503)

# ---------------- Step 1: Gemini subjects/objects (SAM3-ready phrases) ----------------
def step1_gemini_subjects_objects(img_bytes: bytes, mime: str) -> Dict[str, List[Item]]:
    # Minimal schema with optional context; phrases constrained for SAM3 text prompts
    schema = {
        "type": "object",
        "properties": {
            "subjects": {"type": "array", "items": {
                "type": "object",
                "properties": {
                    "name": {"type":"string", "minLength":2, "maxLength":64},
                    "context": {"type":"string"}
                },
                "required": ["name"],
                "additionalProperties": False
            }},
            "objects": {"type": "array", "items": {
                "type": "object",
                "properties": {
                    "name": {"type":"string", "minLength":2, "maxLength":64},
                    "context": {"type":"string"}
                },
                "required": ["name"],
                "additionalProperties": False
            }},
        },
        "required": ["subjects","objects"],
        "additionalProperties": False
    }

    prompt = (
        "Return ONLY JSON matching the schema.\n"
        "Goal: Produce short text prompts (1–4 words) suitable for a segmentation model.\n"
        "List every visually distinct person and every notable non-human object in the image.\n\n"
        "Rules:\n"
        "- Each 'name' must be 1–4 words, no commas, no 'and'.\n"
        "- Use short, concrete, visual labels with exactly one disambiguator such as color, material, action, or relative position.\n"
        "- Use 'man' or 'woman' only if clearly identifiable; otherwise use 'person'.\n"
        "- Do not separate multiple similar items into different labels; use a single label that represents the category.\n"
        "- Include all visible objects, even small or partially visible ones.\n"
        "- 'context' is optional and should be included only if visually meaningful.\n"
    )


    part = Part.from_bytes(data=img_bytes, mime_type=mime or "image/jpeg")
    cfg = GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=schema,
        temperature=0.0,
        top_p=1.0,
        max_output_tokens=4096,
    )
    resp = app.state.gemini.models.generate_content(
        model=GEMINI_MODEL,
        contents=[part, prompt],
        config=cfg,
    )
    if not resp.text:
        # Check if response was truncated due to token limit
        if (hasattr(resp, 'candidates') and resp.candidates and 
            resp.candidates[0].finish_reason and 
            str(resp.candidates[0].finish_reason) == 'FinishReason.MAX_TOKENS'):
            raise ValueError("Response truncated due to token limit. Consider increasing max_output_tokens.")
        raise ValueError(f"Empty response from Gemini API. Response: {resp}")
    
    # Safely parse JSON
    try:
        data = json.loads(resp.text)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON from Gemini API: {e}. Response: {resp.text[:200]}")

    # Cleanup: trim, dedup (case-insensitive), keep optional context
    def _clean(items):
        seen = set()
        out = []
        for x in items or []:
            name = " ".join((x.get("name","")).split())
            if not name:
                continue
            key = name.lower()
            if key in seen:
                continue
            seen.add(key)
            out.append(Item(name=name, context=x.get("context","") or ""))
        return out

    subs = _clean(data.get("subjects", []))
    objs = _clean(data.get("objects", []))
    return {"subjects": subs, "objects": objs}

# ---------------- Step 2: SAM 3 detection + segmentation ----------------
def _move_to_device(obj, device: str, float_dtype: torch.dtype):
    """
    Recursively move/cast tensors in nested structures to the target device/dtype.
    Handles dicts, lists, tuples, and tensors.
    """
    if isinstance(obj, torch.Tensor):
        if obj.is_floating_point():
            return obj.to(device=device, dtype=float_dtype, non_blocking=True)
        return obj.to(device=device, non_blocking=True)
    if isinstance(obj, dict):
        return {k: _move_to_device(v, device, float_dtype) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        seq = [_move_to_device(v, device, float_dtype) for v in obj]
        return type(obj)(seq)
    return obj

def _sam3_segment(
    image: Image.Image,
    items: List[Item],
    *,
    score_threshold: float = SAM3_SCORE_THRESH,
    mask_threshold: float = SAM3_MASK_THRESH,
    reuse_image_embeddings: Optional[bool] = None,
) -> List[List[Instance]]:
    """
    For each item, run SAM3 with a text prompt and return a list of instances.
    """
    if not items:
        return []
    _load_sam3_if_needed()
    proc: Sam3Processor = app.state.sam3_processor
    model: Sam3Model = app.state.sam3_model

    all_results: List[List[Instance]] = []
    started = time.perf_counter()
    reuse = SAM3_REUSE_IMAGE_EMBEDDINGS if reuse_image_embeddings is None else reuse_image_embeddings
    predictions = infer_prompts(image, [it.name.strip() for it in items], processor=proc, model=model,
        move=lambda batch: _move_to_device(dict(batch), DEVICE, SAM3_DTYPE),
        inference_mode=torch.inference_mode, reuse=reuse)
    for outputs, original_sizes in predictions:
        processed = proc.post_process_instance_segmentation(
            outputs,
            threshold=score_threshold,
            mask_threshold=mask_threshold,
            target_sizes=original_sizes,
        )[0]

        masks = processed.get("masks")
        boxes = processed.get("boxes")
        scores = processed.get("scores")

        if masks is None:
            masks_np = []
        else:
            masks_np = masks.cpu().numpy()
            if masks_np.dtype != bool:
                masks_np = masks_np > 0.5

        instances: List[Instance] = []
        boxes_seq = boxes if boxes is not None else []
        scores_seq = scores if scores is not None else []

        for idx, score in enumerate(scores_seq):
            if len(boxes_seq) > idx:
                box_tensor = boxes_seq[idx]
                if hasattr(box_tensor, "detach"):
                    bbox = box_tensor.detach().cpu().tolist()
                else:
                    bbox = list(box_tensor)
            else:
                bbox = [0, 0, 0, 0]

            if hasattr(score, "detach"):
                score_val = float(score.detach().cpu())
            else:
                score_val = float(score)
            mask_arr = masks_np[idx] if len(masks_np) > idx else None
            instances.append(Instance(
                score=score_val,
                bbox=(
                    float(bbox[0]),
                    float(bbox[1]),
                    float(bbox[2]),
                    float(bbox[3]),
                ),
                mask=mask_arr
            ))
        all_results.append(instances)
    logger.info("SAM3 inference prompts=%s reuse_image_embeddings=%s elapsed_seconds=%.3f",
                 len(items), reuse, time.perf_counter() - started)
    return all_results


def _segment_serialized(image, items, **kwargs):
    # Offloading must not increase simultaneous GPU inference in this process.
    with _gpu_inference_lock:
        _visual_runtime.sam_turn()
        return _sam3_segment(image, items, **kwargs)


def _instance_to_payload(inst: Instance, *, mask_encoding="png") -> Dict:
    mask_b64 = None
    area = None
    if inst.mask is not None:
        if mask_encoding == "png":
            mask_b64 = mask_to_png_b64(inst.mask)
        area = int(np.sum(inst.mask))
    result = {
        "score": inst.score,
        "bbox": [int(round(v)) for v in inst.bbox],
        "mask_png_base64": mask_b64,
        "mask_area": area,
    }
    if mask_encoding == PACKED_MASK_ENCODING and inst.mask is not None:
        result.pop("mask_png_base64")
        result.update(pack_mask(inst.mask))
    return result


def _pack_labeled_instances(
    items: List[Item], instances: List[List[Instance]], *, include_context: bool, mask_encoding="png"
) -> List[Dict]:
    out: List[Dict] = []
    for it, inst_list in zip(items, instances):
        row: Dict = {
            "name": it.name,
            "instances": [_instance_to_payload(inst, mask_encoding=mask_encoding) for inst in inst_list],
        }
        if include_context:
            row["context"] = it.context
        out.append(row)
    return out


def _parse_segment_payload_json(raw):
    return parse_single_category(raw, max_prompts=MAX_SEGMENT_OBJECTS,
        default_score=SAM3_SCORE_THRESH, default_mask=SAM3_MASK_THRESH)


def _parse_segment_categories(raw):
    return parse_categories(raw, max_prompts=MAX_SEGMENT_OBJECTS,
        default_score=SAM3_SCORE_THRESH, default_mask=SAM3_MASK_THRESH)


# ---------------- API ----------------
@app.post("/predict")
async def predict(image: UploadFile = File(...)):
    try:
        img_bytes = await image.read()
        
        # Validate file size (prevent OOM)
        if len(img_bytes) > MAX_IMAGE_BYTES:
            return JSONResponse(
                {"error": f"Image too large. Max size: {MAX_IMAGE_BYTES // (1024*1024)}MB"},
                status_code=400
            )
        
        # Safely load image
        try:
            mime = image.content_type or "image/jpeg"
            pil = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        except Exception as e:
            return JSONResponse(
                {"error": f"Invalid or corrupted image: {str(e)}"},
                status_code=400
            )

        # 1) Gemini → labels (+ optional context)
        lists = await asyncio.to_thread(step1_gemini_subjects_objects, img_bytes, mime)
        subjects: List[Item] = lists["subjects"]
        objects:  List[Item] = lists["objects"]

        # 2) SAM 3 → detection + segmentation for each label (multi-instance aware)
        # Skip SAM3 if no items detected
        all_instances = await asyncio.to_thread(_segment_serialized, pil, subjects + objects) if subjects or objects else []
        subj_instances = all_instances[:len(subjects)]
        obj_instances = all_instances[len(subjects):]

        resp = {
            "image_size": {"width": pil.width, "height": pil.height},
            "sam3": {
                "model_path": app.state.sam3_path,
                "score_threshold": SAM3_SCORE_THRESH,
                "mask_threshold": SAM3_MASK_THRESH,
                "device": DEVICE,
            },
            "subjects": _pack_labeled_instances(subjects, subj_instances, include_context=True),
            "objects": _pack_labeled_instances(objects, obj_instances, include_context=True),
        }
        return JSONResponse(resp)
    
    except torch.cuda.OutOfMemoryError as e:
        logging.error(f"CUDA OOM error: {e}")
        return JSONResponse(
            {"error": "GPU out of memory. Try a smaller image or fewer objects."},
            status_code=503
        )
    except Exception as e:
        logging.error(f"Unexpected error in predict endpoint: {e}", exc_info=True)
        return JSONResponse(
            {"error": f"Internal server error: {str(e)}"},
            status_code=500
        )


@app.post("/segment")
async def segment(
    image: UploadFile = File(...),
    payload: str = Form(
        ...,
        description='JSON: objects array; optional score_threshold, mask_threshold (0..1)',
    ),
):
    """
    SAM 3 only: run text-prompted detection/segmentation for caller-supplied prompts.
    No Gemini/LLM. Multipart: image file + form field `payload` (JSON with `objects` array).
    """
    try:
        try:
            subjects, objects, score_threshold, mask_threshold = _parse_segment_categories(payload)
            items = subjects + objects
            mask_encoding = json.loads(payload).get("mask_encoding", "png")
            if mask_encoding not in {"png", PACKED_MASK_ENCODING}:
                raise ValueError("Unsupported mask transfer encoding")
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=400)

        img_bytes = await image.read()
        if len(img_bytes) > MAX_IMAGE_BYTES:
            return JSONResponse(
                {"error": f"Image too large. Max size: {MAX_IMAGE_BYTES // (1024*1024)}MB"},
                status_code=400,
            )

        try:
            pil = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        except Exception as e:
            return JSONResponse(
                {"error": f"Invalid or corrupted image: {str(e)}"},
                status_code=400,
            )

        instances_per_prompt = (
            await asyncio.to_thread(
                _segment_serialized,
                pil,
                items,
                score_threshold=score_threshold,
                mask_threshold=mask_threshold,
            )
            if items
            else []
        )
        packing_started = time.perf_counter()
        resp = {
            "mask_encoding": mask_encoding,
            "image_size": {"width": pil.width, "height": pil.height},
            "sam3": {
                "model_path": app.state.sam3_path,
                "score_threshold": score_threshold,
                "mask_threshold": mask_threshold,
                "device": DEVICE,
            },
            "subjects": _pack_labeled_instances(subjects, instances_per_prompt[:len(subjects)], include_context=False, mask_encoding=mask_encoding),
            "objects": _pack_labeled_instances(objects, instances_per_prompt[len(subjects):], include_context=False, mask_encoding=mask_encoding),
        }
        logger.info("SAM_PERF stage=mask_pack encoding=%s masks=%d elapsed_seconds=%.3f",
                    mask_encoding, sum(len(instances) for instances in instances_per_prompt),
                    time.perf_counter() - packing_started)
        logger.info(
            "[segment] %d prompt(s), image %dx%d, score_threshold=%s, mask_threshold=%s",
            len(items),
            pil.width,
            pil.height,
            score_threshold,
            mask_threshold,
        )
        return JSONResponse(resp)

    except torch.cuda.OutOfMemoryError as e:
        logging.error(f"CUDA OOM error (segment): {e}")
        return JSONResponse(
            {"error": "GPU out of memory. Try a smaller image or fewer prompts."},
            status_code=503,
        )
    except Exception as e:
        logging.error(f"Unexpected error in segment endpoint: {e}", exc_info=True)
        return JSONResponse(
            {"error": f"Internal server error: {str(e)}"},
            status_code=500,
        )


def _unload_sam_for_visual():
    # Caller owns the one physical GPU lock; legacy /predict and /segment use it.
    sam_residency.park(app.state)
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def _visual_serialized(data, mime, payload):
    with _gpu_inference_lock:
        return _visual_runtime.analyze(data, mime, payload, unload_sam=_unload_sam_for_visual)


@app.post('/visual')
async def visual(image: UploadFile = File(...), payload: str = Form(...)):
    # The hosting service remains IAM-authenticated. No public phase controls.
    if not _visual_runtime.enabled:
        return JSONResponse({'error':'Visual candidate is disabled'},status_code=503)
    data=await image.read(MAX_IMAGE_BYTES+1)
    if len(data)>MAX_IMAGE_BYTES:
        return JSONResponse({'error':'Image too large'},status_code=413)
    try:
        parsed=json.loads(payload)
        if not isinstance(parsed,dict):raise ValueError('Invalid request')
        result=await asyncio.to_thread(_visual_serialized,data,image.content_type or 'image/jpeg',parsed)
        return result
    except (ValueError,KeyError):
        return JSONResponse({'error':'Invalid visual request or incomplete response'},status_code=422)
    except Exception:
        logger.error('Visual runtime failed; model phase requires reconciliation')
        return JSONResponse({'error':'Visual runtime unavailable'},status_code=503)


def _visual_batch_serialized(items):
    with _gpu_inference_lock:
        return _visual_runtime.analyze_batch(items, unload_sam=_unload_sam_for_visual)


@app.post('/visual-batch')
async def visual_batch(images: List[UploadFile] = File(...), payload: str = Form(...)):
    if not _visual_runtime.enabled:
        return JSONResponse({'error': 'Visual candidate is disabled'}, status_code=503)
    try:
        parsed = json.loads(payload)
        requests_ = parsed['requests']
        if not 1 <= len(images) == len(requests_) <= _visual_runtime.max_batch_size:
            raise ValueError('Invalid visual batch')
        items = []; total = 0
        for image, request in zip(images, requests_):
            data = await image.read(MAX_IMAGE_BYTES + 1)
            total += len(data)
            if len(data) > MAX_IMAGE_BYTES or total > 32 * 1024 * 1024:
                return JSONResponse({'error': 'Visual batch exceeds input limit'}, status_code=413)
            _visual_runtime.validate(request)
            items.append((data, image.content_type or 'image/jpeg', request))
        return await asyncio.to_thread(_visual_batch_serialized, items)
    except (ValueError, KeyError, TypeError):
        return JSONResponse({'error': 'Invalid visual batch'}, status_code=422)
    except Exception:
        logger.error('Visual batch failed; model phase requires reconciliation')
        return JSONResponse({'error': 'Visual runtime unavailable'}, status_code=503)
