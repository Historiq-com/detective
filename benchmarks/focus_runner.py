"""Finite L4-only SAM batching and Qwen coexistence experiment.

No production endpoint, Gemini calls, or Wasabi writes. Private GCS fixtures and
immutable results. Uses the pinned existing SAM implementation and thresholds.
"""
import asyncio
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

import numpy as np
from PIL import Image
import torch
from google.cloud import storage

import app as sam


def memory():
    line = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,utilization.gpu",
                                    "--format=csv,noheader,nounits"], text=True).strip()
    if "\n" in line or not line.startswith("NVIDIA L4,") and not line.startswith("L4,"):
        raise RuntimeError("Exactly one L4 required")
    fields = [x.strip() for x in line.split(",")]
    return dict(name=fields[0], total_mib=int(fields[1]), used_mib=int(fields[2]), utilization=int(fields[3]))


def repeat_vision(value, count):
    if torch.is_tensor(value):
        if value.shape[0] != 1:
            raise ValueError("Expected one source image embedding")
        return value.repeat(count, *([1] * (value.ndim - 1)))
    if isinstance(value, tuple):
        return tuple(repeat_vision(x, count) for x in value)
    if isinstance(value, list):
        return [repeat_vision(x, count) for x in value]
    if isinstance(value, dict):
        return type(value)(**{k: repeat_vision(v, count) for k,v in value.items()})
    if value is None:
        return None
    raise TypeError("Unknown vision embedding field")


def compact(processed):
    out = []
    for row in processed:
        masks = row.get("masks", [])
        out.append({"scores": row["scores"].detach().float().cpu().tolist(),
            "boxes": row["boxes"].detach().float().cpu().tolist(),
            "masks": [np.packbits(x.detach().cpu().numpy().astype(bool)).tobytes() for x in masks],
            "mask_shapes": [list(x.shape) for x in masks]})
    return out


def digest(value):
    return [{"scores": r["scores"], "boxes": r["boxes"], "mask_shapes": r["mask_shapes"],
             "mask_hashes": [hashlib.sha256(x).hexdigest() for x in r["masks"]]} for r in value]


def parity(left, right):
    if len(left) != len(right):
        return {"equivalent": False, "reason": "prompt_count"}
    mismatches, worst_iou, score_delta, box_delta, masks = 0, 1., 0., 0., 0
    exact_masks = 0
    for a,b in zip(left,right):
        if len(a["scores"]) != len(b["scores"]) or a["mask_shapes"] != b["mask_shapes"]:
            mismatches += 1
            continue
        if a["scores"]:
            score_delta = max(score_delta, float(np.max(np.abs(np.array(a["scores"])-b["scores"]))))
            box_delta = max(box_delta, float(np.max(np.abs(np.round(a["boxes"])-np.round(b["boxes"])))) )
        for x,y in zip(a["masks"],b["masks"]):
            masks += 1
            exact_masks += x == y
            one,two=np.unpackbits(np.frombuffer(x,dtype=np.uint8)),np.unpackbits(np.frombuffer(y,dtype=np.uint8))
            union=np.bitwise_or(one,two).sum()
            worst_iou=min(worst_iou,float(np.bitwise_and(one,two).sum()/union) if union else 1.)
    return {"equivalent": mismatches == 0 and worst_iou >= .999 and score_delta <= .001 and box_delta == 0,
        "exact_pixel_parity": mismatches == 0 and exact_masks == masks,
        "count_mismatches": mismatches, "masks": masks, "exact_masks": exact_masks,
        "minimum_iou": worst_iou, "maximum_score_delta": score_delta, "maximum_rounded_box_delta": box_delta}


def move(value):
    return sam._move_to_device(dict(value), sam.DEVICE, sam.SAM3_DTYPE)


def prompt_batch(image, prompts, batch_size):
    proc,model=sam.app.state.sam3_processor,sam.app.state.sam3_model
    all_results=[]
    with torch.inference_mode():
        vision=model.get_vision_features(**{k:v for k,v in move(proc(images=image,return_tensors="pt")).items() if k=="pixel_values"})
        for offset in range(0,len(prompts),batch_size):
            chunk=prompts[offset:offset+batch_size]
            text=move(proc(text=chunk,return_tensors="pt"))
            output=model(vision_embeds=vision if len(chunk)==1 else repeat_vision(vision,len(chunk)),**text)
            all_results.extend(compact(proc.post_process_instance_segmentation(output,
                threshold=sam.SAM3_SCORE_THRESH,mask_threshold=sam.SAM3_MASK_THRESH,
                target_sizes=[[image.height,image.width]]*len(chunk))))
    return all_results


def image_batch(fixtures,batch_size):
    # Batched image encodings are cached for the entire page's prompt sequence.
    proc,model=sam.app.state.sam3_processor,sam.app.state.sam3_model
    results={item[0]["id"]:[] for item in fixtures}
    encoder_images=0
    with torch.inference_mode():
        for offset in range(0,len(fixtures),batch_size):
            chunk=fixtures[offset:offset+batch_size]
            image_inputs=move(proc(images=[x[1] for x in chunk],return_tensors="pt"))
            vision=model.get_vision_features(pixel_values=image_inputs["pixel_values"])
            encoder_images+=len(chunk)
            def select(value,indices):
                if torch.is_tensor(value):
                    return value.index_select(0,torch.tensor(indices,device=value.device))
                if isinstance(value,(tuple,list)):
                    return type(value)(select(x,indices) for x in value)
                if isinstance(value,dict):
                    return type(value)(**{k:select(v,indices) for k,v in value.items()})
                if value is None:return None
                raise TypeError("Unknown cached vision field")
            for index in range(max(len(item[0]["labels"]) for item in chunk)):
                active=[x for x in chunk if index<len(x[0]["labels"])]
                indices=[i for i,x in enumerate(chunk) if index<len(x[0]["labels"])]
                inputs=move(proc(text=[x[0]["labels"][index] for x in active],return_tensors="pt"))
                sizes=[[x[1].height,x[1].width] for x in active]
                output=model(vision_embeds=select(vision,indices),**inputs)
                values=compact(proc.post_process_instance_segmentation(output,
                    threshold=sam.SAM3_SCORE_THRESH,mask_threshold=sam.SAM3_MASK_THRESH,target_sizes=sizes))
                for item,value in zip(active,values):results[item[0]["id"]].append(value)
    return results,encoder_images


def main():
    client=storage.Client()
    output_uri=os.environ["FOCUS_OUTPUT"]
    bucket=client.bucket(os.environ["FOCUS_BUCKET"])
    manifest=json.loads(bucket.blob("manifest.json").download_as_bytes())
    fixtures=[]
    report={"scope":"direct SAM GPU batching/coexistence; no Hatchet, provider calls or persistence",
        "started_epoch":time.time(),"mode":os.getenv("FOCUS_MODE","sam"),"rows":[],"status":"running",
        "samples":[],"thresholds":{"score":sam.SAM3_SCORE_THRESH,"mask":sam.SAM3_MASK_THRESH}}
    stop=threading.Event()
    def sample():
        while not stop.wait(1):
            try:report["samples"].append({"epoch":time.time(),**memory()})
            except Exception as error:report.setdefault("sample_errors",[]).append(type(error).__name__)
    sampler=threading.Thread(target=sample,daemon=True);sampler.start()
    def save():
        storage.Blob.from_string(output_uri,client=client).upload_from_string(json.dumps(report),if_generation_match=0)
    try:
        report["gpu"]=memory()
        for item in manifest["images"]:
            data=bucket.blob(item["image"]).download_as_bytes()
            if hashlib.sha256(data).hexdigest()!=item["sha256"]:raise ValueError("Source changed")
            with Image.open(io.BytesIO(data)) as raw:image=raw.convert("RGB")
            if item["labels"]:fixtures.append((item,image))
        assert fixtures and len(fixtures)<=32
        sam.app.state.sam3_model=None;sam.app.state.sam3_processor=None;sam.app.state._sam3_lock=threading.Lock()
        started=time.perf_counter();sam._load_sam3_if_needed();torch.cuda.synchronize()
        report["load_seconds"]=time.perf_counter()-started;report["resident_memory"]=memory()
        prompt_batch(fixtures[0][1],fixtures[0][0]["labels"],1)
        baseline={}
        for rep in range(1 if report["mode"]=="qwen" else 2):
            for batch in ([1] if report["mode"]=="qwen" else ([1,2,4,8] if rep==0 else [8,4,2,1])):
                for item,image in fixtures:
                    torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();started=time.perf_counter()
                    try:
                        value=prompt_batch(image,item["labels"],batch);torch.cuda.synchronize()
                        row={"kind":"prompt","repetition":rep,"batch":batch,"source_id":item["id"],
                            "prompts":len(item["labels"]),"seconds":time.perf_counter()-started,
                            "peak_torch_allocated_bytes":torch.cuda.max_memory_allocated(),"result":digest(value)}
                        if batch==1 and rep==0:baseline[item["id"]]=value
                        if item["id"] in baseline:row["parity"]=parity(baseline[item["id"]],value)
                        report["rows"].append(row)
                    except torch.cuda.OutOfMemoryError:
                        report["rows"].append({"kind":"prompt","batch":batch,"source_id":item["id"],"error":"oom"})
                        torch.cuda.empty_cache();break
        for rep in range(0 if report["mode"]=="qwen" else 2):
            for batch in ([2,4] if rep==0 else [4,2]):
                torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();started=time.perf_counter()
                try:
                    values,encodes=image_batch(fixtures,batch);torch.cuda.synchronize()
                    report["rows"].append({"kind":"image","repetition":rep,"batch":batch,
                        "seconds":time.perf_counter()-started,"pages":len(fixtures),"encoder_images":encodes,
                        "peak_torch_allocated_bytes":torch.cuda.max_memory_allocated(),
                        "parity":{key:parity(baseline[key],value) for key,value in values.items()}})
                except torch.cuda.OutOfMemoryError:
                    report["rows"].append({"kind":"image","batch":batch,"error":"oom"});torch.cuda.empty_cache()
        if report["mode"]=="qwen":
            # Independent Transformers environment, shared physical L4. SAM stays
            # resident. Exclusive inference; no overlap is claimed or enabled.
            start=time.time()
            proc=subprocess.Popen(["/opt/qwen-venv/bin/python","/app/qwen_probe.py"])
            deadline=time.monotonic()+300
            while not Path("/tmp/qwen-ready.json").exists():
                if proc.poll() is not None:raise RuntimeError("Qwen child failed to load")
                if time.monotonic()>deadline:proc.kill();proc.wait();raise TimeoutError("Qwen load deadline")
                time.sleep(.2)
            report["coexistence_memory"]=memory()
            report["sam_qwen_resident"]=[]
            for item,image in fixtures:
                started=time.perf_counter();value=prompt_batch(image,item["labels"],1)
                report["sam_qwen_resident"].append({"source_id":item["id"],"seconds":time.perf_counter()-started,
                    "parity":parity(baseline[item["id"]],value)})
            Path("/tmp/qwen-go").touch()
            try:proc.wait(timeout=900)
            except subprocess.TimeoutExpired:proc.kill();proc.wait();raise
            report["qwen_child"]={"returncode":proc.returncode,"started_epoch":start,"finished_epoch":time.time()}
            # Recheck unchanged SAM behavior after the second process released GPU.
            after=prompt_batch(fixtures[0][1],fixtures[0][0]["labels"],1)
            report["sam_after_qwen_parity"]=parity(baseline[fixtures[0][0]["id"]],after)
        report["status"]="finished"
    except BaseException as error:
        report["status"]="failed";report["error_type"]=type(error).__name__;raise
    finally:
        stop.set();sampler.join(timeout=5)
        report["finished_epoch"]=time.time();save()
        print(json.dumps({"status":report["status"],"rows":len(report["rows"])}),flush=True)


if __name__=="__main__":main()
