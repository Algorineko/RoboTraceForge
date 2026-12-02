"""Offline tests for the paid-API cost gate (no network, no real keys)."""
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from roboforge import api_gate


ARMED_ENV = {
    "RTF_ALLOW_PAID_API": "1",
    "QINIU_API_KEY": "sk-test-not-real",
    "RTF_API_BUDGET_CNY": "50",
}

ENABLED_CFG = {"paid_inference_enabled": True, "api_budget_cny": 50}


@pytest.fixture
def ledger(tmp_path):
    return tmp_path / "api_ledger.json"


def test_refuses_when_flag_off(ledger):
    env = {**ARMED_ENV, "RTF_ALLOW_PAID_API": "0"}
    g = api_gate.gate_status(env=env, teacher_cfg=ENABLED_CFG, ledger_path=ledger)
    assert not g.ok
    assert any("RTF_ALLOW_PAID_API" in r for r in g.reasons)


def test_refuses_missing_key(ledger):
    env = {**ARMED_ENV, "QINIU_API_KEY": ""}
    g = api_gate.gate_status(env=env, teacher_cfg=ENABLED_CFG, ledger_path=ledger)
    assert not g.ok
    assert any("QINIU_API_KEY" in r for r in g.reasons)


def test_refuses_placeholder_key(ledger):
    env = {**ARMED_ENV, "QINIU_API_KEY": "EMPTY"}
    g = api_gate.gate_status(env=env, teacher_cfg=ENABLED_CFG, ledger_path=ledger)
    assert not g.ok
    assert any("placeholder" in r for r in g.reasons)


def test_refuses_zero_budget(ledger):
    env = {**ARMED_ENV, "RTF_API_BUDGET_CNY": "0"}
    g = api_gate.gate_status(env=env, teacher_cfg=ENABLED_CFG, ledger_path=ledger)
    assert not g.ok
    assert any("RTF_API_BUDGET_CNY" in r for r in g.reasons)


def test_refuses_disabled_teacher_cfg(ledger):
    g = api_gate.gate_status(env=ARMED_ENV,
                             teacher_cfg={"paid_inference_enabled": False, "api_budget_cny": 50},
                             ledger_path=ledger)
    assert not g.ok
    assert any("paid_inference_enabled" in r for r in g.reasons)


def test_refuses_cfg_budget_below_env_budget(ledger):
    g = api_gate.gate_status(env=ARMED_ENV,
                             teacher_cfg={"paid_inference_enabled": True, "api_budget_cny": 5},
                             ledger_path=ledger)
    assert not g.ok
    assert any("api_budget_cny" in r for r in g.reasons)


def test_refuses_when_ledger_exceeds_budget(ledger):
    ledger.write_text(json.dumps({"records": [{"cost_cny": 49.99}]}))
    g = api_gate.gate_status(env=ARMED_ENV, teacher_cfg=ENABLED_CFG, ledger_path=ledger,
                             planned_cost_cny=0.5)
    assert not g.ok
    assert any("exceeds budget" in r for r in g.reasons)


def test_passes_when_fully_armed(ledger):
    g = api_gate.gate_status(env=ARMED_ENV, teacher_cfg=ENABLED_CFG, ledger_path=ledger)
    assert g.ok, g.reasons
    assert g.spend_cny == 0.0
    assert g.budget_cny == 50.0


def test_budget_is_min_of_env_and_cfg(ledger):
    g = api_gate.gate_status(env={**ARMED_ENV, "RTF_API_BUDGET_CNY": "10"},
                             teacher_cfg={"paid_inference_enabled": True, "api_budget_cny": 50},
                             ledger_path=ledger)
    assert g.ok
    assert g.budget_cny == 10.0


def test_estimate_math():
    # 1000 in * 0.001 + 1000 out * 0.003 = 0.004 CNY
    assert api_gate.estimate_cny({"prompt_tokens": 1000, "completion_tokens": 1000}) == pytest.approx(0.004)
    assert api_gate.estimate_cny({}) == 0.0
    assert api_gate.estimate_cny({"prompt_tokens": None, "completion_tokens": 500}) == pytest.approx(0.0015)


def test_worst_case_reservation():
    # 2000 in + 32768 out, one probe: 0.002 + 0.098304
    assert api_gate.worst_case_probe_cost_cny(32768, 1) == pytest.approx(0.002 + 0.098304)


def test_ledger_append_is_atomic_and_cumulative(tmp_path):
    p = tmp_path / "api_ledger.json"
    api_gate.append_ledger({"cost_cny": 0.01}, p)
    api_gate.append_ledger({"cost_cny": 0.02}, p)
    data = json.loads(p.read_text())
    assert len(data["records"]) == 2
    assert api_gate.total_spend_cny(p) == pytest.approx(0.03)
    assert not list(tmp_path.glob("*.tmp"))
