"""A contract that keeps invented figures, routes and actions out of generated text.

The writer receives numbered facts and refers to them: ``{F3}`` for a figure, ``{P1}`` for a route
through the system, ``{A2}`` for an action that was tested. Code puts the values in, so a writer
cannot misquote one. An answer is rejected when it types a figure itself, cites something that does
not exist, names a node that its citations do not concern, recommends an action that it does not
cite, or leaves out a severe finding.

The checks cannot tell whether the words around the citations are true.

This module needs pydantic only, so that an evaluation elsewhere can use the same checks.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Sequence

from pydantic import BaseModel, ConfigDict, Field, model_validator

CITATION = re.compile(r"\{([FPA]\d+)\}")

#: Words that recommend an action. They may only be used about an action that is cited.
ADVICE = {
    "harden": re.compile(r"\bharden\w*", re.I),
    "backup": re.compile(r"\bback(?:ing|ed|s)?[- ]?ups?\b", re.I),
    "isolate": re.compile(r"\b(?:isolat|quarantin|disconnect)\w*", re.I),
    "restore": re.compile(r"\b(?:restor|repair)\w*", re.I),
    "inspect": re.compile(r"\b(?:inspect|monitor)\w*", re.I),
    "other": re.compile(r"\b(?:patch|segment|firewall|rerout|replac|redundan)\w*", re.I),
}


class Fact(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(description="F for a figure, P for a route, A for an action.")
    says: str = Field(description="What the value is.")
    value: str
    about: list[str] = Field(default_factory=list, description="Names of the nodes concerned.")
    must_report: bool = False
    needs: str | None = Field(
        default=None, description="Another fact, which the same finding has to cite."
    )


class _Finding(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(max_length=90, description="The conclusion, in a few words.")
    text: str = Field(
        max_length=600,
        description="Two or three sentences for the operator. Write every figure, route and "
        "action as a citation such as {F3}, {P1} or {A2}, and name the nodes that the cited "
        "figures are about.",
    )


def problems(title: str, text: str, facts: Sequence[Fact], names: Collection[str]) -> list[str]:
    """Why a finding cannot be shown, in words that help the writer correct it."""
    known = {f.id: f for f in facts}
    whole = f"{title} {text}"
    ids = list(dict.fromkeys(CITATION.findall(whole)))
    out = [f"{c} does not exist" for c in ids if c not in known]
    cited = [known[c] for c in ids if c in known]
    if not ids:
        out.append("no fact is cited")

    # A reader sees routes and actions written out, so the nodes in them count as named.
    shown = _split(fill(whole, [f for f in facts if f.id[0] != "F"]), names)[0]
    for f in cited:
        missing = [n for n in f.about if n not in shown]
        if missing:
            out.append(f"{f.id} is about {', '.join(missing)}, which the finding does not name")
        if f.needs and f.needs not in ids:
            out.append(f"{f.id} has to be cited together with {f.needs}")

    named, rest = _split(CITATION.sub(" ", whole), names)
    covered = {n for f in cited for n in f.about}
    foreign = sorted(named - covered)
    if foreign:
        out.append(f"no cited fact is about {', '.join(foreign)}")
    bare = re.findall(r"\b[FPA]\d+\b", rest)
    if bare:
        out.append(f"write {', '.join(f'{{{c}}}' for c in dict.fromkeys(bare))} with its braces")
        rest = re.sub(r"\b[FPA]\d+\b", " ", rest)
    typed = re.findall(r"\S*[\d%]\S*", rest)
    if typed:
        out.append(f"figures must be citations, but the text contains {', '.join(typed[:5])}")
    if re.search(r"[{}]|->|\u2192", rest):
        out.append("braces and arrows are only for citations such as {F1}, {P1} or {A1}")
    actions = " ".join(f.value for f in cited if f.id[0] == "A")
    for word in ADVICE.values():
        used = word.search(rest)
        if used and not word.search(actions):
            out.append(f'"{used.group()}" is an action, and no cited action says so')
    return out


def _split(text: str, names: Collection[str]) -> tuple[set[str], str]:
    """Nodes named in a text, and the text without them.

    Longest names first and whole names only: "Power zone 1" is not in "Power zone 12".
    """
    found = set()
    for name in sorted(names, key=len, reverse=True):
        text, count = re.subn(rf"(?<!\w){re.escape(name)}(?!\w)", " ", text)
        if count:
            found.add(name)
    return found, text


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
    """Replace citations of the given facts with their values."""
    value = {f.id: f.value for f in facts}
    return CITATION.sub(lambda m: value.get(m.group(1), m.group()), text)
