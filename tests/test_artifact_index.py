from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest

from nanoquant_amd.qwen import MODEL_FORMAT, verify_artifact


class ArtifactIndexTests(unittest.TestCase):
    def test_rejects_same_size_corruption_and_missing_index_entries(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            names = ('auxiliary.pt', 'config/config.json', 'config/tokenizer.json',
                     'config/tokenizer_config.json', 'blocks/000.pt')
            payload = b'content'
            for name in names:
                path = root / name
                path.parent.mkdir(exist_ok=True)
                path.write_bytes(payload)
            manifest = {'format': MODEL_FORMAT, 'files': {name: len(payload) for name in names},
                        'digest_sha256': {name: sha256(payload).hexdigest() for name in names},
                        'blocks': 1, 'parameter_count': 20, 'distilled': False}
            index = root / 'manifest.json'
            index.write_text(json.dumps(manifest))
            info = verify_artifact(root)
            self.assertEqual(info['sealed_bundle_bytes'], len(payload) * len(names) + index.stat().st_size)
            (root / 'blocks/000.pt').write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError, 'integrity check failed'):
                verify_artifact(root)
            del manifest['files']['blocks/000.pt'], manifest['digest_sha256']['blocks/000.pt']
            index.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'omits'):
                verify_artifact(root)

    def test_rejects_non_object_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'manifest.json').write_text('[]')
            with self.assertRaisesRegex(ValueError, 'Expected a sealed'):
                verify_artifact(root)
