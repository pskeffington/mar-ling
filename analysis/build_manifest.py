import hashlib
import json
import platform
import sys

import matplotlib
import networkx
import numpy
import pandas
import scipy

from marling.config import EVIDENCE, ROOT, SEED

EXCLUDED = ("__pycache__",)


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    target = EVIDENCE / "environment_manifest.json"
    files = [path for path in sorted(ROOT.rglob("*"))
             if path.is_file() and path != target and not any(part in EXCLUDED for part in path.parts)]
    manifest = {
        "archive": ROOT.name, "seed": SEED, "python": sys.version.split()[0], "platform": platform.platform(),
        "packages": {"numpy": numpy.__version__, "scipy": scipy.__version__, "pandas": pandas.__version__,
                     "matplotlib": matplotlib.__version__, "networkx": networkx.__version__},
        "file_count": len(files),
        "sha256": {str(path.relative_to(ROOT)): checksum(path) for path in files},
    }
    with open(target, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)


if __name__ == "__main__":
    main()
