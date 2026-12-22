"""Print one part of the results as notices, which the GitHub API can return.

A step may show ten notices, so the workflow runs this once per part.
"""

import base64
import json
import sys
import zlib
from pathlib import Path

CHUNK = 3500
PER_STEP = 10

part = int(sys.argv[1])
out = Path("out")
results = {"report": (out / "report.md").read_text(), "calls": json.loads((out / "calls.json").read_text())}
for stage, key in (("triaged", "triage"), ("verified", "verdict")):
    file = out / f"{stage}.json"
    if file.exists():
        results[key] = {lead["url"]: lead.get(key) for lead in json.loads(file.read_text())}
packed = base64.b64encode(zlib.compress(json.dumps(results, ensure_ascii=False).encode(), 9)).decode()
chunks = [packed[i:i + CHUNK] for i in range(0, len(packed), CHUNK)]
for index in range(part * PER_STEP, min((part + 1) * PER_STEP, len(chunks))):
    print(f"::notice title=part {index + 1} of {len(chunks)}::{chunks[index]}")
