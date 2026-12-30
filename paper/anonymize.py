"""Build the anonymous supplementary material for double-blind review.

Packs the committed tree (``git archive HEAD``) into ``paper/supplementary.zip``, without the
non-anonymous PDF and archives, and with the author's name, the repository's address and commit
identifiers replaced. Fails if a name is left anywhere in a text file.

Usage:
    python paper/anonymize.py
"""

from __future__ import annotations

import io
import re
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).parents[1]
OUT = ROOT / "paper" / "supplementary.zip"
# This script holds the names it removes, so it stays out as well.
DROP = re.compile(r"^(paper/(main\.pdf|arxiv\.zip|supplementary\.zip|anonymize\.py)|image\.png)$")
REPLACE = (
    ("https://github.com/Polpii/agentic-decision-engine", "https://anonymous.invalid/repository"),
    ("Paul-Peter Arslan", "Anonymous authors"),
    ("Institute for Future Technologies", "Anonymous institution"),
    ("Polpii", "anonymous"),
)
#: Commit identifiers lead to the public repository through a search engine.
COMMIT = (
    (re.compile(r'("commit": ")[0-9a-f]{7,40}"'), r'\1removed"'),
    (re.compile(r"\b(?=[0-9a-f]*[a-f])(?=[0-9a-f]*\d)[0-9a-f]{7}\b"), "(commit)"),
)
NAMES = re.compile(r"arslan|polpii|future technologies", re.IGNORECASE)


def main() -> None:
    archive = subprocess.run(
        ["git", "archive", "--format=zip", "HEAD"],  # noqa: S607 - git from the PATH
        cwd=ROOT,
        capture_output=True,
        check=True,
    ).stdout
    left = []
    with (
        zipfile.ZipFile(io.BytesIO(archive)) as source,
        zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as target,
    ):
        for item in source.infolist():
            if item.is_dir() or DROP.match(item.filename):
                continue
            data = source.read(item)
            try:
                text = data.decode("utf-8")
            except UnicodeDecodeError:
                target.writestr(f"supplementary/{item.filename}", data)
                continue
            for old, new in REPLACE:
                text = text.replace(old, new)
            if item.filename.endswith((".md", ".json")):
                for pattern, new in COMMIT:
                    text = pattern.sub(new, text)
            if NAMES.search(text):
                left.append(item.filename)
            target.writestr(f"supplementary/{item.filename}", text)
    if left:
        OUT.unlink()
        raise SystemExit(f"names left in: {', '.join(left)}")
    print(f"wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
