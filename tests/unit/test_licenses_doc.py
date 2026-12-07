"""T3 step 3.5: the licence audit is hand-written, so a test keeps it in step with the registry.

The audit is prose a human reviews, not a rendered table, so it cannot be generated from the code
without losing its quotes. What *can* be checked mechanically is coverage: every candidate the
registry knows appears in the audit with the same verdict, and the audit's evidence links are real
URLs. Adding a candidate without auditing it fails here instead of shipping quietly.
"""

from __future__ import annotations

import re
from pathlib import Path

from voiceiso.models.registry import entries

AUDIT = Path("docs/reports/model-licenses.md")


def _text() -> str:
    assert AUDIT.is_file(), "the licence audit is missing; T3.5 is not done"
    return AUDIT.read_text(encoding="utf-8")


def test_every_registered_candidate_has_a_row_with_its_verdict() -> None:
    text = _text()
    for entry in entries():
        rows = [line for line in text.splitlines() if line.startswith(f"| `{entry.id}`")]
        assert rows, f"{entry.id} is not audited in {AUDIT}"
        row = rows[0]
        assert entry.license.verdict in row, (
            f"{entry.id} is registered as {entry.license.verdict!r} but the audit row says otherwise: {row}"
        )


def test_the_audit_quotes_the_rights_holders_instead_of_asserting() -> None:
    # Quotes are wrapped across blockquoted lines in Markdown, so drop the markers and collapse
    # whitespace before looking for the sentence.
    text = " ".join(_text().replace("\n> ", " ").split())
    assert "are provided only for scientific purposes" in text, "the Demucs weight quote is missing"
    assert "educational purposes only" in text, "the MUSDB18-HQ quote is missing"
    assert "D-002" in text, "the audit must point at the open licensing decision"


def test_every_evidence_link_is_https() -> None:
    links = re.findall(r"https?://[^\s>)]+", _text())
    assert links, "no evidence links in the audit"
    insecure = [link for link in links if not link.startswith("https://")]
    assert not insecure, f"non-https evidence links: {insecure}"
