"""Choice of the reasoner behind the agents.

``ADIE_REASONER`` (or the ``--reasoner`` option) accepts:

* ``surrogate``: the offline, rule-based stand-in. Default. Free, deterministic, not an LLM.
* ``anthropic:<model>``: Claude through the Anthropic API, e.g. ``anthropic:claude-opus-5-5``.
* ``ollama:<model>``: a model served locally by Ollama, free of charge.
* ``openai:<model>``: any server that speaks the OpenAI chat protocol, such as vLLM on your own
  graphics cards. ``ADIE_OPENAI_URL`` gives its address, ``ADIE_OPENAI_KEY`` its key if it has one.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources

import yaml
from langchain_core.language_models import BaseChatModel
from pydantic import SecretStr

from adie.agents.surrogate import SurrogateChatModel


@dataclass(frozen=True)
class Reasoner:
    spec: str
    model: BaseChatModel
    is_llm: bool
    deterministic: bool
    price_in: float | None  # USD per million tokens, None when unknown
    price_out: float | None

    @property
    def label(self) -> str:
        return self.spec if self.is_llm else "Offline surrogate (rules, not an LLM)"


def default_spec() -> str:
    return os.environ.get("ADIE_REASONER", "surrogate").strip() or "surrogate"


@lru_cache(maxsize=4)
def get_reasoner(spec: str) -> Reasoner:
    if spec == "surrogate":
        return Reasoner(spec, SurrogateChatModel(), False, True, 0.0, 0.0)
    provider, _, name = spec.partition(":")
    if not name:
        raise ValueError(f"reasoner {spec!r} must be 'surrogate' or 'provider:model'")
    if provider == "anthropic":
        try:
            from langchain_anthropic import ChatAnthropic
        except ImportError as exc:
            raise ValueError("install the extra first: pip install 'adie[anthropic]'") from exc
        # No refusal fallback to another model: an experiment must know which model answered.
        # A refusal ends the agent's turn and the deterministic fallback takes over.
        model: BaseChatModel = ChatAnthropic(
            model=name,
            max_tokens=16_000,
            output_config={"effort": os.environ.get("ADIE_EFFORT", "medium")},
        )
        price = _prices().get(name, {})
        return Reasoner(spec, model, True, False, price.get("input"), price.get("output"))
    if provider == "ollama":
        try:
            from langchain_ollama import ChatOllama
        except ImportError as exc:
            raise ValueError("install the extra first: pip install 'adie[ollama]'") from exc
        local = ChatOllama(
            model=name,
            temperature=0,
            # Ollama cuts longer prompts without an error, and its default is too short here.
            num_ctx=int(os.environ.get("ADIE_OLLAMA_CONTEXT", "16384")),
            num_predict=2048,
            reasoning=os.environ.get("ADIE_OLLAMA_THINKING", "off") != "off",
        )
        return Reasoner(spec, local, True, False, 0.0, 0.0)
    if provider == "openai":
        url = os.environ.get("ADIE_OPENAI_URL", "")
        if not url:
            # Without it the client would send requests to a paid public service.
            raise ValueError("set ADIE_OPENAI_URL, for example http://gpu-server:8000/v1")
        try:
            from langchain_openai import ChatOpenAI
        except ImportError as exc:
            raise ValueError("install the extra first: pip install 'adie[openai]'") from exc
        served = ChatOpenAI(
            model=name,
            base_url=url,
            api_key=SecretStr(os.environ.get("ADIE_OPENAI_KEY") or "none"),
            temperature=0,
            max_completion_tokens=2048,
            timeout=120,
        )
        # The price depends on who runs the server, so no cost is claimed.
        return Reasoner(spec, served, True, False, None, None)
    raise ValueError(f"unknown reasoner provider {provider!r}")


@lru_cache(maxsize=1)
def _prices() -> dict[str, dict[str, float]]:
    text = (resources.files("adie.agents") / "pricing.yaml").read_text("utf-8")
    return yaml.safe_load(text)["models"]
