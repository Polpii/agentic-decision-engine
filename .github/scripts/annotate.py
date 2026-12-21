"""Turns failed tests in a JUnit report into GitHub annotations, which anyone can read on the run.

Usage: python annotate.py REPORT.xml [TITLE] < extra.txt
Extra text on standard input, such as the end of the server's log, becomes one more annotation.
"""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET


def escape(text: str) -> str:
    return text.replace("%", "%25").replace("\r", "").replace("\n", "%0A")


def main(report: str, title: str = "Test") -> None:
    # The report is written by our own pytest run in the same job, not by an outsider.
    for case in ET.parse(report).getroot().iter("testcase"):  # noqa: S314
        for problem in (*case.findall("failure"), *case.findall("error")):
            message = (problem.get("message") or "") + "\n" + (problem.text or "")[-1500:]
            print(f"::error title={title}: {case.get('name')}::{escape(message.strip())}")
    if not sys.stdin.isatty():
        extra = sys.stdin.read()[-2500:].strip()
        if extra:
            print(f"::warning title={title}: end of the server log::{escape(extra)}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
