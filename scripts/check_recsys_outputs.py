"""Fail if committed recommender outputs could expose user-level data.

    python scripts/check_recsys_outputs.py reports/recsys

Checks every file under the directory for:
* Steam64 account ids, profile URLs or user-identifier field names;
* 16-hex pseudonyms produced by src/recsys/data.pseudonymise;
* tables long enough to be per-user rather than aggregate;
* oversized files;
* personalised dashboard examples that are not labelled synthetic.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

STEAM64 = re.compile(r"\b7656119\d{10}\b")
PROFILE = re.compile(r"steamcommunity\.com/(id|profiles)/", re.I)
PSEUDONYM = re.compile(r"(?<![0-9a-fA-F.eE+-])[0-9a-f]{16}(?![0-9a-fA-F])")
USER_FIELDS = re.compile(
    r"\"(user_id|username|user_raw|steam_id)\"\s*:\s*[\"\[]|^(user_id|username),", re.M)
MAX_BYTES = 2_000_000
MAX_CSV_ROWS = 5_000


def check(root: Path) -> list[str]:
    problems = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        if p.stat().st_size > MAX_BYTES:
            problems.append(f"{p}: larger than {MAX_BYTES} bytes")
        if p.suffix in {".png", ".npz"}:
            continue
        text = p.read_text(errors="replace")
        for name, rx in (("Steam64 id", STEAM64), ("profile URL", PROFILE),
                         ("user field", USER_FIELDS)):
            if rx.search(text):
                problems.append(f"{p}: contains {name}")
        hits = [h for h in PSEUDONYM.findall(text) if re.search("[a-f]", h)]
        if hits:
            problems.append(f"{p}: {len(hits)} pseudonym-like tokens, e.g. {hits[0]}")
        if p.suffix == ".csv" and text.count("\n") > MAX_CSV_ROWS:
            problems.append(f"{p}: {text.count(chr(10))} rows looks row-level, not aggregate")
        if p.name == "demo.json":
            demo = json.loads(text)
            bad = [k for k in demo.get("synthetic_profiles", {}) if not k.startswith("Synthetic")]
            if bad:
                problems.append(f"{p}: unlabelled personal profiles {bad}")
    return problems


if __name__ == "__main__":
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "reports/recsys")
    issues = check(root)
    for i in issues:
        print("FAIL", i)
    print(f"checked {root}: {'OK' if not issues else f'{len(issues)} problem(s)'}")
    sys.exit(1 if issues else 0)
