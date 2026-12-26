"""Content-addressed sidecars for evaluation JSON and compiled model artifacts."""
import hashlib
import json
import tempfile
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def atomic_write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    f = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    tmp = Path(f.name)
    try:
        with f:
            f.write(data)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


class ArtifactCache:
    """A result is reusable only when both inputs and outputs still match."""
    def __init__(self, output, stage, inputs, *, companions=(), **options):
        self.output = Path(output)
        self.outputs = [self.output, *map(Path, companions)]
        self.stamp = self.output.with_name(self.output.name + '.cache.json')
        # Preserve order (e.g. BIN vs ONNX, named multi-model comparisons).
        self.key = {'stage': stage, 'options': options, 'inputs': [
            [str(Path(p).resolve()), digest(p)] for p in inputs
        ]}

    def valid(self):
        try:
            meta = json.loads(self.stamp.read_text())
            return (meta['key'] == self.key and
                    meta['outputs'] == [digest(p) for p in self.outputs])
        except (OSError, ValueError, KeyError, TypeError):
            return False

    def load_json(self):
        # Validate the exact bytes being returned, even if another run publishes
        # to the same path while we read the cache.
        try:
            meta = json.loads(self.stamp.read_text())
            if meta['key'] == self.key:
                data = self.output.read_bytes()
                if meta['outputs'] == [hashlib.sha256(data).hexdigest()]:
                    return json.loads(data)
        except (OSError, ValueError, KeyError, TypeError):
            pass
        return None

    def _record(self, outputs):
        meta = {'key': self.key, 'outputs': outputs}
        atomic_write(self.stamp, json.dumps(meta, indent=2).encode())

    def record(self):
        self._record([digest(p) for p in self.outputs])

    def save_json(self, result):
        data = json.dumps(result, indent=2).encode()
        atomic_write(self.output, data)
        # A concurrent writer must never get this run's key for its output.
        self._record([hashlib.sha256(data).hexdigest()])
