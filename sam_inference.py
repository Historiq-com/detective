"""Request-local SAM image feature reuse; instance packing remains in app.py."""
def infer_prompts(image, prompts, *, processor, model, move, inference_mode, reuse=False):
    with inference_mode():
        vision = None
        sizes = [[image.height, image.width]]
        if reuse:
            image_inputs = move(processor(images=image, return_tensors="pt"))
            vision = model.get_vision_features(pixel_values=image_inputs["pixel_values"])
            original = image_inputs.get("original_sizes")
            if original is not None:
                sizes = original.tolist()
        for prompt in prompts:
            if reuse:
                batch = move(processor(text=prompt, return_tensors="pt"))
                output = model(vision_embeds=vision, **batch)
                target_sizes = sizes
            else:
                batch = move(processor(images=image, text=prompt, return_tensors="pt"))
                output = model(**batch)
                original = batch.get("original_sizes")
                target_sizes = original.tolist() if original is not None else sizes
            yield output, target_sizes
