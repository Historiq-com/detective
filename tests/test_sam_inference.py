from contextlib import nullcontext
from types import SimpleNamespace
import unittest

from sam_inference import infer_prompts


class EmbeddingReuseTests(unittest.TestCase):
    def test_reuse_encodes_once_and_preserves_prompt_results_and_dimensions(self):
        for reuse in (False, True):
            calls = []
            class Processor:
                def __call__(self, images=None, text=None, **kwargs):
                    result = {"input_ids": text} if text is not None else {}
                    if images is not None:
                        result.update(pixel_values="image", original_sizes=SimpleNamespace(tolist=lambda: [[40, 30]]))
                    return result
            class Model:
                def get_vision_features(self, **kwargs):
                    calls.append("embedding")
                    return "image-features"
                def __call__(self, **kwargs):
                    if "vision_embeds" in kwargs:
                        self_test.assertEqual(kwargs["vision_embeds"], "image-features")
                        self_test.assertNotIn("pixel_values", kwargs)
                    return {"prompt": kwargs["input_ids"]}
            self_test = self
            outputs = list(infer_prompts(SimpleNamespace(width=30, height=40), ["ship", "person", "ship"],
                processor=Processor(), model=Model(), move=lambda value: value, inference_mode=nullcontext, reuse=reuse))
            self.assertEqual(outputs, [({"prompt": prompt}, [[40, 30]]) for prompt in ("ship", "person", "ship")])
            self.assertEqual(calls, ["embedding"] if reuse else [])

    def test_embeddings_are_not_shared_between_requests(self):
        class Model:
            count = 0
            def get_vision_features(self, **kwargs):
                self.count += 1
                return self.count
            def __call__(self, **kwargs):
                return kwargs["vision_embeds"]
        model = Model()
        processor = lambda **kwargs: {"pixel_values": "image"} if "images" in kwargs else {"input_ids": "label"}
        results = [list(infer_prompts(SimpleNamespace(height=1, width=1), ["label"], processor=processor,
            model=model, move=lambda value: value, inference_mode=nullcontext, reuse=True)) for _ in range(2)]
        self.assertEqual(results, [[(1, [[1, 1]])], [(2, [[1, 1]])]])
