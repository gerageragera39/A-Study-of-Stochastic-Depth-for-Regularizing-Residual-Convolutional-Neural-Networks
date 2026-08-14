from __future__ import annotations

from pathlib import Path


MOJIBAKE_MARKERS = ("вЂ", "Г—", "в”", "\ufffd")


def test_documentation_contains_no_known_encoding_artifacts() -> None:
    documentation_files = [Path("README.md"), *Path(".").glob("*/README.md")]
    findings = []

    for path in documentation_files:
        text = path.read_text(encoding="utf-8")
        for line_number, line in enumerate(text.splitlines(), start=1):
            for marker in MOJIBAKE_MARKERS:
                if marker in line:
                    findings.append(f"{path}:{line_number}: {marker!r}")

    assert not findings, "Encoding artifacts found:\n" + "\n".join(findings)
