"""Show pinned URLs and checksums. Does not connect to the network."""

import json
from pathlib import Path

rows = json.loads((Path(__file__).resolve().parent / "sources.json").read_text())
for key, record in rows.items():
    print(key, record["bytes"], "bytes")
    print(record["url"])
    print(record["sha256"])
