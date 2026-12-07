


docker run --rm -p 8080:8080 \
  -v $HOME/.config/gcloud:/root/.config/gcloud:ro \
  -e GOOGLE_CLOUD_PROJECT="vlgo-site-567f8" \
  -e GOOGLE_CLOUD_LOCATION="us-central1" \
  subjobj-sam2

  gcloud run deploy seg-api-dev \
  --source . \
  --region us-central1 \
  --service-account vertex-ai-app@vlgo-site-567f8.iam.gserviceaccount.com \
  --cpu 4 --memory 8Gi \
  --timeout 1200 \
  --no-allow-unauthenticated

## What this service does
- FastAPI endpoint `/predict` takes an image file.
- Gemini 3 (Vertex AI) proposes subjects/objects as text prompts.
- Meta SAM 3 runs detection and segmentation for each prompt (multi-instance), returning boxes, scores, and masks (base64 PNG).

## Local run (CPU)
```bash
cd /Users/dserrentino/detective
# Install deps (uses uv; falls back to pip if you prefer)
uv pip install -r requirements.txt

# Point to local SAM3 weights
export SAM3_LOCAL_PATH=/Users/dserrentino/sam3

# Start API (pick a port)
uv run --python .venv/bin/python uvicorn app:app --host 0.0.0.0 --port 8000
```

## Quick test
```bash
# Health
curl -i http://localhost:8000/healthz
# Predict
curl -X POST http://localhost:8000/predict \
  -F "image=@testfile.png;type=image/png" \
  -o resp.json
```

## Env vars that matter
- `SAM3_LOCAL_PATH` (required for local) or `SAM3_GCS_URI` (for Cloud Run) points to the SAM3 model folder.
- `GOOGLE_CLOUD_PROJECT` (defaults to `vlgo-site-567f8`) for Gemini auth; location is fixed to `global`.

## Auto-compatible SAM optimization

`SAM3_REUSE_IMAGE_EMBEDDINGS=false` preserves the initial per-prompt baseline. Set it to `true` only for controlled validation of request-local image feature reuse through the supported `get_vision_features` / `vision_embeds` API. Transformers is pinned to `5.0.0`; validate the built runtime and weights on the target GPU before production deployment. Protocol tests do not establish numerical mask equivalence.

The normal `/segment` endpoint preserves both `subjects` and `objects`. Its optional payload field `mask_encoding=bits-zlib-v1` returns lossless packed binary masks instead of encoding each mask as PNG on the GPU service's CPU. It acknowledges that encoding in the response. Consumers must validate dimensions and decompressed sizes and construct PNGs during CPU finalization; the default remains `png`. This option changes transport only, with identical thresholds, scores, boxes and mask pixels. Benchmark and validate on L4 before enabling it for Auto.

Both `/predict` and `/segment` retain the same `_sam3_segment`, post-processing, instance ordering, thresholds, and payload packer. A Photo Analysis request combines subject/object prompts for one feature computation when reuse is enabled, then restores the original categories. Inference runs off the event loop behind one process-local GPU lock. Features are discarded with the request. No prompt batches, image resizing changes, cross-request embedding cache, or concurrent GPU inference are introduced.

The shared Detective service remains a single scarce allocation. Staging and production Hatchet namespaces do not coordinate admission automatically; schedule validation outside production use. Run `python -m unittest discover -s tests -v` for the lightweight reuse protocol checks, then compare full masks/boxes/scores and throughput against the baseline on representative pages before enabling reuse.
# Verified model artifacts and readiness

`model-artifacts.json` pins the required Hugging Face model/processor/tokenizer files by size and SHA-256. Local and downloaded files must match; partial directories and alternate `sam3.pt` checkpoints cannot satisfy loading. `SAM3_ARTIFACT_MANIFEST` can select an explicitly reviewed replacement manifest. Runtime downloads use GCS generation preconditions, temporary files, integrity checks and atomic rename. Docker/Cloud Build include only the required files, excluding the duplicate alternate checkpoint and download caches. Keep the license with the artifacts. Regenerate/review the manifest deliberately when changing weights.

`/healthz` remains process liveness. `/readyz` returns 503 until lazy SAM loading succeeds and 200 afterward; polling it does not initiate loading. Do not configure it as a startup probe without also arranging explicit model preload. `SAM_PERF` records artifact/model load time; readiness time alone does not measure request-triggered cold latency.

## Shared visual candidate for Auto v2

The default image and `/segment` retain sequential SAM inference. `/visual` is
unavailable unless `VISUAL_SHARED_ENABLED` and `VISUAL_SHARED_VALIDATED` are explicitly
true. `Dockerfile.visual` isolates the vLLM 0.34 runtime from SAM Transformers 5.0.0
and starts the local companion asleep. `visual_entrypoint.py` supervises both child
processes and propagates termination. No third GPU or public phase-control endpoint
is introduced.

The same service lock covers every SAM and Qwen turn: park the loaded SAM weights
on CPU, wake local Qwen, drain bounded native requests, sleep Qwen, then restore
SAM to GPU. Weights are loaded once; image features remain request-local. Unknown
phase requires a confirmed sleep before SAM. Keep the service private with GCP IAM;
all Hatchet callers must also use the shared physical admission key.

`/visual-batch` accepts up to `VISUAL_MAX_BATCH_SIZE` (eight by default, at most 32)
and 32 MiB combined image bytes. Each member has its own pinned schema and output
cap. Results preserve successful siblings and explicit retryability/usage for failed
members. The one physical lock spans all requests and their phase transitions;
this does not increase global GPU admission or enable SAM prompt/image batching.
`VISUAL_PROFILE=compact-batched-v1` restores constrained whitespace and enables
prefix caching with the measured compact prompt. Sequence capacity is eight and
Qwen memory remains .65 so it can share the instance with SAM.

The original eight-source pilot validated memory coexistence but missed costs;
this compact batched revision still needs exact-container confirmation, semantic
review, SAM parity, sustained economics and live scheduling traces. Release flags
remain disabled by default. An isolated paid benchmark is not a deployed service
or production rollout. Legacy single-request contracts remain supported.

The shared visual entrypoint starts HTTP liveness while the private vLLM engine
warms. A supervisor-owned `VISUAL_ENGINE_READY_FILE` is created only after engine
health and the initial sleep acknowledgement; all model control calls wait for
it. The marker is removed on startup and shutdown. `/visual-readyz` checks this
marker without inference; `/readyz` continues to describe lazy SAM readiness.
Cloud Run should use a TCP startup probe and callers should verify visual
readiness before exposing an interactive test session. Companion controls stay
on loopback and every GPU request still uses the same physical lock.
