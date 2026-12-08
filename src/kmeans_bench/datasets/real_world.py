from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

from . import ARCHIVE_URL
from .model import Dataset

CLOUD_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/undocumented/taylor/cloud.data"
CLOUD_SHA256 = "8a66607e0f4f05905213ca237ab9e793793f471c3e293ed1455cbdc8ba9e2731"
SPAM_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/spambase/spambase.data"
SPAM_SHA256 = "b1ef93de71f97714d3d7d4f58fc9f718da7bbc8ac8a150eff2778616a8097b12"
ARCHIVE_SHA256 = "90cf685c16c8536e6e8d3953c1748f9c9a7a5883163bfaa8f1cf2eacecdf3f61"


def _verified_bytes(data_dir, filename, url, digest):
    path = data_dir / filename
    if path.exists():
        content = path.read_bytes()
    else:
        with urlopen(url, timeout=30) as response:
            content = response.read()
    if sha256(content).hexdigest() != digest:
        raise ValueError(f"Checksum mismatch. Expected the original {filename} at {path}")
    if not path.exists():
        data_dir.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=data_dir, delete=False) as cache:
            cache.write(content)
        temporary = Path(cache.name)
        try:
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    return content


def load_cloud(data_dir):
    content = _verified_bytes(data_dir, "cloud.data", CLOUD_URL, CLOUD_SHA256)
    rows = []
    for line in content.splitlines():
        tokens = line.split()
        if len(tokens) == 10:
            try:
                rows.append([float(token) for token in tokens])
            except ValueError:
                continue
    if len(rows) != 2048:
        raise ValueError(f"Expected two 1,024-row Cloud blocks, found {len(rows)} numeric rows")
    return Dataset(np.asarray(rows[:1024]), metadata={
        "source_url": CLOUD_URL, "source_sha256": CLOUD_SHA256, "block": 1, "scaling": "raw",
    })


def load_spam(data_dir, *, include_target):
    content = _verified_bytes(data_dir, "spambase.data", SPAM_URL, SPAM_SHA256)
    rows = np.loadtxt(BytesIO(content), delimiter=",")
    if rows.shape != (4601, 58):
        raise ValueError(f"Expected a 4,601 × 58 Spam matrix, found {rows.shape}")
    points = rows if include_target else rows[:, :-1].copy()
    return Dataset(points, metadata={
        "source_url": SPAM_URL, "source_sha256": SPAM_SHA256, "scaling": "raw",
        "target_column_included": include_target,
    })


def load_intrusion(data_dir):
    content = _verified_bytes(data_dir, "kMeansppTest.zip", ARCHIVE_URL, ARCHIVE_SHA256)
    member = "intrusion_input.txt"
    with ZipFile(BytesIO(content)) as archive, archive.open(member) as source:
        points = np.loadtxt(source, comments="//")
    if points.shape != (494019, 35):
        raise ValueError(f"Expected a 494,019 × 35 Intrusion matrix, found {points.shape}")
    return Dataset(points, metadata={
        "source_url": ARCHIVE_URL, "source_sha256": ARCHIVE_SHA256, "archive_member": member, "scaling": "raw",
    })
