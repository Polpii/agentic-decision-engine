from __future__ import annotations

import pytest

from adie.core import Action, ActionType
from adie.environments import ENVIRONMENTS
from adie.policy import Constraints, PolicyEngine
from adie.policy.access import KeyRing, Permission, load_keyring
from adie.policy.expressions import Expression, PolicyExpressionError


def act(kind: str, target: str) -> Action:
    return Action(type=ActionType(kind), target=target)


class TestExpressions:
    @pytest.mark.parametrize(
        ("source", "expected"),
        [
            ("a.x > 1 and 'k' in a.tags", True),
            ("not (a.x == 2) or a.x < 0", False),
            ("0 < a.x <= 2", True),
            ("a.x * 2 - 1 >= 3", True),
            ("a.x in [1, 3]", False),
            ("a.x == -2", False),
        ],
    )
    def test_evaluates(self, source, expected):
        assert Expression(source).evaluate({"a": {"x": 2, "tags": ["k"]}}) is expected

    @pytest.mark.parametrize(
        "source",
        [
            "__import__('os').system('true')",
            "(lambda: 1)()",
            "[x for x in a]",
            "a[0]",
            "f'{a}'",
            "a if b else c",
            "2 ** 99999",
        ],
    )
    def test_refuses_anything_beyond_comparisons(self, source):
        with pytest.raises(PolicyExpressionError):
            Expression(source)

    def test_python_attributes_are_out_of_reach(self):
        with pytest.raises(PolicyExpressionError, match="unknown fact"):
            Expression("a.__class__ == 1").evaluate({"a": {}})

    def test_unknown_fact_is_an_error_not_a_pass(self):
        with pytest.raises(PolicyExpressionError):
            Expression("plan.typo > 1").evaluate({"plan": {"cost": 1}})


class TestRules:
    @pytest.fixture
    def check(self, chain):
        system = chain.compile()

        def run(*plan: Action, allowance: float = 100, **limits):
            return PolicyEngine.for_domain("custom").check(
                list(plan), graph=chain, system=system, constraints=Constraints(**limits),
                allowance=allowance, belief=[0.9, 0.1, 0.1], evaluation=None, baseline=None,
            )  # fmt: skip

        return run

    def rules(self, verdict, effect="deny"):
        return {f.rule for f in verdict.findings if f.effect == effect}

    def test_empty_plan_is_always_allowed(self, check):
        assert check(allowance=0, max_isolations=0).allowed

    def test_budget(self, check):
        assert self.rules(check(act("harden", "a"), allowance=2.9)) == {"budget-ceiling"}
        assert check(act("harden", "a"), allowance=3.0).allowed

    def test_protected_node_cannot_be_isolated(self, check):
        assert "protected-never-isolated" in self.rules(check(act("isolate", "c")))

    def test_one_action_per_node(self, check):
        verdict = check(act("isolate", "a"), act("harden", "a"))
        assert "one-action-per-node" in self.rules(verdict)

    def test_limits(self, check):
        plan = act("isolate", "a"), act("isolate", "b")
        assert "isolation-limit" in self.rules(check(*plan, max_isolations=1))
        assert "action-limit" in self.rules(check(*plan, max_actions=1))

    def test_unknown_target(self, check):
        assert self.rules(check(act("harden", "ghost"))) == {"known-target"}

    def test_large_spend_needs_approval(self, check):
        verdict = check(act("restore", "a"), total_budget=10)
        assert verdict.allowed
        assert verdict.requires_approval

    def test_isolating_a_probably_healthy_node_warns(self, check):
        assert self.rules(check(act("isolate", "b")), "warn") == {"isolating-likely-healthy"}

    def test_availability_sacrifice_uses_evidence(self, context):
        healthy = [
            n.id for n in context.graph.nodes
            if context.belief[context.system.index[n.id]] < 0.1 and "protected" not in n.tags
        ]  # fmt: skip
        context.constraints = Constraints(max_availability_sacrifice=0.0)
        verdict = context.check([act("isolate", healthy[0])])
        assert "availability-sacrifice" in self.rules(verdict)


@pytest.mark.parametrize("domain", [*ENVIRONMENTS, "custom"])
def test_rule_files_load_for_every_domain(domain):
    engine = PolicyEngine.for_domain(domain)
    assert len(engine.rules) >= 11


def test_forbidden_actions_follow_domain_rules(mission_factory):
    ctx = mission_factory(environment="cybersecurity").build_context()
    allowed = {a.key for a in ctx.candidates()}
    assert "harden:control-1" not in allowed
    assert "isolate:control-1" not in allowed
    assert "restore:control-1" in allowed


class TestAccess:
    def test_roles(self):
        ring = KeyRing("ann:analyst:k1,bob:approver:k2")
        analyst, approver = ring.authenticate("k1"), ring.authenticate("k2")
        assert analyst.can(Permission.CREATE)
        assert not analyst.can(Permission.APPROVE)
        assert approver.can(Permission.APPROVE)
        assert not approver.can(Permission.CREATE)
        assert ring.authenticate("nope") is None
        assert ring.authenticate("") is None

    @pytest.mark.parametrize("spec", ["bad", "a:king:k", "a:viewer:", ","])
    def test_rejects_malformed_configuration(self, spec):
        with pytest.raises(ValueError, match=r"name:role:key|no API key"):
            KeyRing(spec)

    def test_real_keys_disable_demo_keys(self, monkeypatch):
        monkeypatch.setenv("ADIE_API_KEYS", "ann:admin:secret")
        ring, demo = load_keyring()
        assert not demo
        assert ring.authenticate("demo-analyst") is None
