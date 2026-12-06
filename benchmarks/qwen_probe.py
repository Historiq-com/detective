"""Opt-in fixed Qwen enumeration probe; SAM remains resident in parent process."""
import hashlib
import io
import json
import os
from pathlib import Path
import time

from google.cloud import storage
from PIL import Image
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor


def main():
    client=storage.Client();bucket=client.bucket(os.environ["FOCUS_BUCKET"])
    manifest=json.loads(bucket.blob("manifest.json").download_as_bytes())
    model_id=os.getenv("QWEN_MODEL_ID","Qwen/Qwen3.5-0.8B")
    revision=os.getenv("QWEN_MODEL_REVISION","2fc06364715b967f1860aea9cf38778875588b17")
    model_path=os.getenv("QWEN_MODEL_PATH","/opt/qwen-model")
    report={"model":model_id,"revision":revision,
        "scope":"Enumeration feasibility, SAM resident; no independently annotated quality claim; metadata generation not replaced",
        "started_epoch":time.time(),"rows":[],"status":"running"}
    try:
        started=time.perf_counter()
        model=AutoModelForImageTextToText.from_pretrained(model_path,torch_dtype=torch.bfloat16,
            attn_implementation="sdpa").to("cuda").eval()
        processor=AutoProcessor.from_pretrained(model_path)
        report["load_seconds"]=time.perf_counter()-started
        Path("/tmp/qwen-ready.json").write_text(json.dumps({"ready":True,"epoch":time.time()}))
        deadline=time.monotonic()+300
        while not Path("/tmp/qwen-go").exists():
            if time.monotonic()>deadline:raise TimeoutError("SAM coexistence probe did not release Qwen")
            time.sleep(.2)
        # Real selected source pixels; no resize is silently adopted for SAM.
        # Qwen's explicit capped processor resolution is an experimental profile.
        selected=[x for x in manifest["images"] if x["id"] in {"02","03","05","08","11"}]
        prompt=('Identify distinct visible categories, not every instance. '
                'Put people/animals in subjects and other physical things in objects. '
                'Return only JSON {"subjects":[{"name":"short noun phrase"}],'
                '"objects":[{"name":"short noun phrase"}]}. '
                'Use at most 16 distinct categories total; add "incomplete":true if more are needed. '
                'Never repeat a category. Never use generic filler such as "small object". '
                'Use short segmentation labels. Do not infer dates, identities or unseen items.')
        report["prompt_version"]="bounded-categories-v2"
        report["max_output_tokens"]=384
        for rep in range(2):
            for item in selected:
                data=bucket.blob(item["image"]).download_as_bytes()
                if hashlib.sha256(data).hexdigest()!=item["sha256"]:raise ValueError("Fixture changed")
                with Image.open(io.BytesIO(data)) as raw:image=raw.convert("RGB")
                messages=[{"role":"user","content":[{"type":"image","image":image},
                                                         {"type":"text","text":prompt}]}]
                torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter()
                inputs=processor.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,
                    enable_thinking=False,return_dict=True,return_tensors="pt",
                    processor_kwargs={"min_pixels":3136,"max_pixels":1048576}).to(model.device)
                with torch.inference_mode():
                    output=model.generate(**inputs,max_new_tokens=384,do_sample=False)
                torch.cuda.synchronize();elapsed=time.perf_counter()-start
                text=processor.decode(output[0,inputs["input_ids"].shape[-1]:],skip_special_tokens=True)
                stripped=text.strip()
                if stripped.startswith("```json"):stripped=stripped[7:]
                if stripped.startswith("```"):stripped=stripped[3:]
                if stripped.endswith("```"):stripped=stripped[:-3]
                valid=False;parsed=None
                try:
                    parsed=json.loads(stripped)
                    valid=isinstance(parsed,dict) and all(isinstance(parsed.get(k),list) and
                        all(isinstance(x,dict) and isinstance(x.get("name"),str) and x["name"].strip()
                            for x in parsed[k]) for k in ("subjects","objects"))
                except (ValueError,TypeError):pass
                report["rows"].append({"source_id":item["id"],"repetition":rep,"seconds":elapsed,
                    "output_tokens":int(output.shape[-1]-inputs["input_ids"].shape[-1]),
                    "output_cap_hit":int(output.shape[-1]-inputs["input_ids"].shape[-1])==384,
                    "input_tokens":int(inputs["input_ids"].shape[-1]),
                    "image_grid_thw":inputs["image_grid_thw"].tolist() if "image_grid_thw" in inputs else None,
                    "declared_incomplete":bool(parsed.get("incomplete")) if isinstance(parsed,dict) else None,
                    "schema_valid":valid,"result":parsed if valid else None,
                    "raw":text,"peak_torch_allocated_bytes":torch.cuda.max_memory_allocated()})
                print(json.dumps({"source_id":item["id"],"seconds":elapsed,"valid":valid}),flush=True)
        report["status"]="finished"
    except BaseException as error:
        report["status"]="failed";report["error_type"]=type(error).__name__;raise
    finally:
        report["finished_epoch"]=time.time()
        bucket.blob(os.getenv("QWEN_RESULT_BLOB","results/qwen-enumeration.json")).upload_from_string(json.dumps(report),if_generation_match=0)


if __name__=="__main__":main()
