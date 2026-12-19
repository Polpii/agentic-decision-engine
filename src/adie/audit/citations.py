"""A contract that keeps invented figures out of generated text.

The writer receives numbered facts and refers to them as ``{F3}``. Code puts the values in, so a
writer cannot misquote one. An answer is rejected when it types a figure itself, cites a fact that
does not exist, quotes a fact without naming the node it is about, or leaves out a severe finding.

This module needs pydantic only, so that an evaluation elsewhere can use the same checks.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Sequence

from pydantic import BaseModel, ConfigDict, Field, model_validator

CITATION = re.compile(r"\{(F\d+)\}")


class Fact(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    says: str = Field(description="What the value measures.")
    value: str
    about: list[str] = Field(default_factory=list, description="Names of the nodes concerned.")
    must_report: bool = False


class _Finding(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(max_length=90, description="The conclusion, in a few words.")
    text: str = Field(
        max_length=600,
        description="Two or three sentences for the operator. Write every figure as a citation "
        "such as {F3}, and name the nodes that the cited facts are about.",
    )


def problems(title: str, text: str, facts: Sequence[Fact], names: Collection[str]) -> list[str]:
    """Why a finding cannot be shown, in words that help the writer correct it."""
    known = {f.id: f for f in facts}
    whole = f"{title} {text}"
    cited = list(dict.fromkeys(CITATION.findall(whole)))
    out = [f"{c} does not exist" for c in cited if c not in known]
    if not cited:
        out.append("no fact is cited")
    for c in cited:
        missing = [n for n in known[c].about if not _names(whole, n)] if c in known else []
        if missing:
            out.append(f"{c} is about {', '.join(missing)}, which the finding does not name")
    rest = CITATION.sub(" ", whole)
    for name in sorted(names, key=len, reverse=True):
        rest = re.sub(rf"(?<!\w){re.escape(name)}(?!\w)", " ", rest)
    typed = re.findall(r"\S*[\d%]\S*", rest)
    if typed:
        out.append(f"figures must be citations, but the text contains {', '.join(typed[:5])}")
    return out


def _names(text: str, name: str) -> bool:
    """Whole names only, so that "Power zone 1" is not found in "Power zone 12"."""
    return re.search(rf"(?<!\w){re.escape(name)}(?!\w)", text) is not None


def answer_schema(facts: Sequence[Fact], names: Collection[str]) -> type[BaseModel]:
    """Schema of the final answer for one set of facts. Invalid answers explain themselves."""

    class AuditExplanation(BaseModel):
        """The findings to show, most important first."""

        model_config = ConfigDict(extra="forbid")

        findings: list[_Finding] = Field(min_length=1, max_length=5)

        @model_validator(mode="after")
        def _check(self) -> AuditExplanation:
            out = [
                f"finding {k}: {p}"
                for k, f in enumerate(self.findings, 1)
                for p in problems(f.title, f.text, facts, names)
            ]
            cited = {c for f in self.findings for c in CITATION.findall(f"{f.title} {f.text}")}
            out += [
                f"{f.id} must be reported" for f in facts if f.must_report and f.id not in cited
            ]
            if out:
                raise ValueError("; ".join(out))
            return self

    return AuditExplanation


def fill(text: str, facts: Sequence[Fact]) -> str:
    """Replace citations with their values."""
    value = {f.id: f.value for f in facts}
    return CITATION.sub(lambda m: value[m.group(1)], text)
