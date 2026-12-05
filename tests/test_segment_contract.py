import json
import unittest

from segment_contract import parse_categories


class SegmentCategoryTests(unittest.TestCase):
    def test_subjects_and_objects_keep_category_order_and_thresholds(self):
        subjects, objects, score, mask = parse_categories(json.dumps({
            "subjects": [{"name": "person"}], "objects": [{"name": "chair"}, "table"],
            "score_threshold": .6, "mask_threshold": .7}))
        self.assertEqual([x.name for x in subjects], ["person"])
        self.assertEqual([x.name for x in objects], ["chair", "table"])
        self.assertEqual((score, mask), (.6, .7))
        subjects, objects, _, _ = parse_categories('{"objects":["ship"]}')
        self.assertEqual(subjects, [])
        self.assertEqual([x.name for x in objects], ["ship"])

    def test_combined_prompt_limit_and_invalid_categories_fail_closed(self):
        with self.assertRaises(ValueError):
            parse_categories(json.dumps({"subjects": ["person"] * 65, "objects": ["chair"] * 64}))
        for value in ['{}', '{"subjects":"person"}', '{"subjects":[],"objects":null}']:
            with self.assertRaises(ValueError):
                parse_categories(value)
