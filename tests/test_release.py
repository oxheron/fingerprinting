import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import librarytranscribe


sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import build_librarytranscribe_release as release  # noqa: E402


class ReleaseBuilderTests(unittest.TestCase):
    def test_version_matches_source(self):
        self.assertEqual(librarytranscribe.__version__, release.project_version())

    def test_threshold_validation_requires_every_model_class(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "thresholds.json"
            path.write_text(json.dumps({"kick": 0.5}))
            with self.assertRaisesRegex(ValueError, "missing model classes"):
                release.validate_thresholds(path)

            path.write_text(json.dumps({
                name: 0.5 for name in release.CLASS_NAMES
            }))
            release.validate_thresholds(path)

    def test_threshold_validation_rejects_non_finite_and_boolean_values(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "thresholds.json"
            values = {name: 0.5 for name in release.CLASS_NAMES}
            values["kick"] = True
            path.write_text(json.dumps(values))
            with self.assertRaisesRegex(ValueError, "kick"):
                release.validate_thresholds(path)

            values["kick"] = float("nan")
            path.write_text(json.dumps(values))
            with self.assertRaisesRegex(ValueError, "kick"):
                release.validate_thresholds(path)

    def test_wheel_validation_checks_payload_version_and_entry_point(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            wheel = Path(temp_dir) / "librarytranscribe-0.4.0-py3-none-any.whl"
            dist_info = "librarytranscribe-0.4.0.dist-info"
            with zipfile.ZipFile(wheel, "w") as archive:
                for name in release.REQUIRED_WHEEL_MEMBERS:
                    archive.writestr(name, "")
                archive.writestr(
                    f"{dist_info}/METADATA",
                    "Name: librarytranscribe\nVersion: 0.4.0\n")
                archive.writestr(
                    f"{dist_info}/entry_points.txt",
                    "[console_scripts]\n"
                    "librarytranscribe = librarytranscribe:main\n")

            release.validate_wheel(wheel, "0.4.0")
            with self.assertRaisesRegex(ValueError, "wheel version"):
                release.validate_wheel(wheel, "0.4.1")

    def test_publish_asset_is_idempotent_but_protects_different_content(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "source"
            target = root / "out" / "asset"
            source.write_bytes(b"same")
            self.assertEqual("created", release.publish_asset(source, target))
            self.assertEqual("unchanged", release.publish_asset(source, target))
            source.write_bytes(b"different")
            with self.assertRaises(FileExistsError):
                release.publish_asset(source, target)
            self.assertEqual(b"same", target.read_bytes())

    def test_documented_install_url_matches_release_version(self):
        project_root = Path(__file__).parent.parent
        docs = (project_root / "docs" / "librarytranscribe.md").read_text()
        version = librarytranscribe.__version__
        self.assertIn(f"/download/v{version}/", docs)
        self.assertIn(f"librarytranscribe-{version}-py3-none-any.whl", docs)

    def test_checkpoint_validation_requires_matching_output_head(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            checkpoint = root / "best.pt"
            checkpoint.write_bytes(b"training checkpoint")
            out = root / "model.pt"
            fake_torch = SimpleNamespace(
                load=mock.Mock(return_value={
                    "model": {
                        "head.weight": SimpleNamespace(shape=(10, 256)),
                        "head.bias": SimpleNamespace(shape=(10,)),
                    },
                    "config": {},
                }),
                save=mock.Mock(),
            )
            with mock.patch.dict(sys.modules, {"torch": fake_torch}):
                with self.assertRaisesRegex(ValueError, "11 model classes"):
                    release.strip_checkpoint(
                        checkpoint, out, expected_classes=11)


if __name__ == "__main__":
    unittest.main()
