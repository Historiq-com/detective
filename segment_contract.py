"""SAM caller-label parsing, independent of GPU/runtime imports."""
import json
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

@dataclass
class Item:
    name: str
    context: str = ""

def _parse_optional_threshold(key: str, data: Dict) -> Optional[float]:
    if key not in data:
        return None
    v = data[key]
    if not isinstance(v, (int, float)):
        raise ValueError(f"{key} must be a number")
    f = float(v)
    if not (0.0 <= f <= 1.0):
        raise ValueError(f"{key} must be between 0 and 1 inclusive")
    return f

def parse_single_category(raw: str, *, max_prompts=128, default_score=.5, default_mask=.5) -> Tuple[List[Item], float, float]:
    """Parse multipart JSON for /segment: objects array plus optional SAM post-process thresholds."""
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON: {e}") from e
    if not isinstance(data, dict):
        raise ValueError("JSON must be an object with an 'objects' array")
    objs = data.get("objects")
    if objs is None:
        raise ValueError("Missing required key 'objects' (array of SAM text prompts)")
    if not isinstance(objs, list):
        raise ValueError("'objects' must be an array")
    if len(objs) > max_prompts:
        raise ValueError(
            f"Too many prompts ({len(objs)}); max is {max_prompts}. "
            "Split into multiple requests or set max_prompts."
        )

    score_override = _parse_optional_threshold("score_threshold", data)
    mask_override = _parse_optional_threshold("mask_threshold", data)
    score_threshold = score_override if score_override is not None else default_score
    mask_threshold = mask_override if mask_override is not None else default_mask

    items: List[Item] = []
    for i, o in enumerate(objs):
        if isinstance(o, str):
            name = " ".join(o.split()).strip()
        elif isinstance(o, dict):
            name = " ".join((o.get("name") or "").split()).strip()
        else:
            raise ValueError(f"objects[{i}] must be a string or an object with 'name'")
        if not name:
            raise ValueError(f"objects[{i}] has an empty prompt")
        items.append(Item(name=name, context=""))
    return items, score_threshold, mask_threshold

def parse_categories(raw: str, *, max_prompts=128, default_score=.5, default_mask=.5):
    data = json.loads(raw)
    if not isinstance(data, dict) or not any(key in data for key in ("subjects", "objects")):
        raise ValueError("JSON must contain subjects or objects arrays")
    thresholds = {key: data[key] for key in ("score_threshold", "mask_threshold") if key in data}
    groups = []
    for category in ("subjects", "objects"):
        items, score, mask = parse_single_category(json.dumps({**thresholds, "objects": data.get(category, [])}), max_prompts=max_prompts, default_score=default_score, default_mask=default_mask)
        groups.append(items)
    if sum(map(len, groups)) > max_prompts:
        raise ValueError(f"Too many combined subject/object prompts; max is {max_prompts}")
    return *groups, score, mask
