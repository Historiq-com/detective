import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from model_artifacts import ensure_artifacts, load_manifest


class ModelArtifactsTests(unittest.TestCase):
    def manifest(self):
        return {"artifacts": [{"name": name, "size": len(name),
                 "sha256": hashlib.sha256(name.encode()).hexdigest()}
                for name in ("model.safetensors", "config.json")]}

    def test_only_required_files_are_fetched_and_partial_downloads_are_not_visible(self):
        with tempfile.TemporaryDirectory() as root:
            fetched = []
            def fetch(name, path):
                fetched.append(name)
                Path(path).write_bytes(name.encode())
            manifest = self.manifest()
            count = ensure_artifacts(root, manifest, fetch=fetch)
            self.assertEqual(fetched, ["model.safetensors", "config.json"])
            self.assertEqual(count, sum(x["size"] for x in manifest["artifacts"]))
            self.assertEqual(ensure_artifacts(root, manifest, fetch=fetch), 0)
            self.assertFalse((Path(root) / "sam3.pt").exists())

    def test_corrupt_download_is_rejected_and_temporary_file_removed(self):
        with tempfile.TemporaryDirectory() as root:
            def fetch(name, path):
                Path(path).write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError, "mismatch"):
                ensure_artifacts(root, self.manifest(), fetch=fetch)
            self.assertEqual(list(Path(root).iterdir()), [])

    def test_missing_and_corrupt_local_artifacts_fail_closed(self):
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(FileNotFoundError):
                ensure_artifacts(root, self.manifest())
            (Path(root) / "model.safetensors").write_bytes(b"x" * len("model.safetensors"))
            with self.assertRaisesRegex(ValueError, "checksum"):
                ensure_artifacts(root, self.manifest())

    def test_repository_manifest_is_complete_and_excludes_alternate_checkpoint(self):
        manifest = load_manifest(Path(__file__).resolve().parents[1] / "model-artifacts.json")
        names = {item["name"] for item in manifest["artifacts"]}
        self.assertNotIn("sam3.pt", names)
        self.assertIn("LICENSE", names)
        self.assertFalse(any(name.startswith(".cache") for name in names))
