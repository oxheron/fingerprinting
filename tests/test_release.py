import json
import sys
import tempfile
import unittest
from pathlib import Path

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


if __name__ == "__main__":
    unittest.main()
