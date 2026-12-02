"""Cost gate and spend ledger for the paid teacher API.

Every paid request must pass `gate_status` first; every response appends a
record to the ledger so cumulative spend stays visible and bounded. Zero
dependencies beyond PyYAML (already pinned for the CPU venv).
"""
from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

# Published non-cached rates per 1K tokens (docs/teacher.md; verify at runtime).
DEFAULT_INPUT_RATE_CNY_PER_1K = 0.001
DEFAULT_OUTPUT_RATE_CNY_PER_1K = 0.003

LEDGER_PATH = Path("reports/api_ledger.json")
TEACHER_CONFIG_PATH = Path("configs/teacher.yaml")


@dataclass
class GateResult:
    ok: bool
    reasons: list[str] = field(default_factory=list)
    spend_cny: float = 0.0
    budget_cny: float = 0.0


def load_teacher_config(path: str | Path = TEACHER_CONFIG_PATH) -> dict:
    import yaml

    return yaml.safe_load(Path(path).read_text()) or {}


def read_ledger(path: str | Path = LEDGER_PATH) -> dict:
    p = Path(path)
    if not p.exists():
        return {"records": []}
    return json.loads(p.read_text())


def total_spend_cny(path: str | Path = LEDGER_PATH) -> float:
    ledger = read_ledger(path)
    return float(sum(r.get("cost_cny", 0.0) for r in ledger.get("records", [])))


def estimate_cny(
    usage: dict,
    in_rate: float = DEFAULT_INPUT_RATE_CNY_PER_1K,
    out_rate: float = DEFAULT_OUTPUT_RATE_CNY_PER_1K,
) -> float:
    """Cost of one usage dict {prompt_tokens, completion_tokens} in CNY."""
    prompt = float(usage.get("prompt_tokens") or 0)
    completion = float(usage.get("completion_tokens") or 0)
    return prompt / 1000.0 * in_rate + completion / 1000.0 * out_rate


def worst_case_probe_cost_cny(
    max_tokens_per_probe: int,
    n_probes: int,
    in_tokens_per_probe: int = 2000,
    in_rate: float = DEFAULT_INPUT_RATE_CNY_PER_1K,
    out_rate: float = DEFAULT_OUTPUT_RATE_CNY_PER_1K,
) -> float:
    """Upper bound for a probe run, so the gate can reserve before spending."""
    return n_probes * (
        in_tokens_per_probe / 1000.0 * in_rate
        + max_tokens_per_probe / 1000.0 * out_rate
    )


def gate_status(
    env: dict | None = None,
    teacher_cfg: dict | None = None,
    ledger_path: str | Path = LEDGER_PATH,
    planned_cost_cny: float = 0.0,
) -> GateResult:
    """Refuse paid inference unless every condition holds.

    Conditions: RTF_ALLOW_PAID_API=1; QINIU_API_KEY set (not a placeholder);
    RTF_API_BUDGET_CNY>0; teacher.yaml paid_inference_enabled; teacher.yaml
    api_budget_cny >= env budget; cumulative spend + planned <= min(budgets).
    """
    env = os.environ if env is None else env
    reasons: list[str] = []

    if env.get("RTF_ALLOW_PAID_API") != "1":
        reasons.append("RTF_ALLOW_PAID_API must be 1 (got %r)" % env.get("RTF_ALLOW_PAID_API"))

    key = env.get("QINIU_API_KEY", "")
    if not key:
        reasons.append("QINIU_API_KEY is not set")
    elif key == "EMPTY":
        reasons.append("QINIU_API_KEY is a placeholder")

    try:
        env_budget = float(env.get("RTF_API_BUDGET_CNY", "0"))
    except ValueError:
        reasons.append("RTF_API_BUDGET_CNY is not a number: %r" % env.get("RTF_API_BUDGET_CNY"))
        env_budget = 0.0
    if env_budget <= 0:
        reasons.append("RTF_API_BUDGET_CNY must be > 0")

    cfg = teacher_cfg if teacher_cfg is not None else load_teacher_config()
    if not cfg.get("paid_inference_enabled"):
        reasons.append("configs/teacher.yaml paid_inference_enabled is not true")

    cfg_budget = float(cfg.get("api_budget_cny") or 0)
    if cfg_budget < env_budget:
        reasons.append(
            "configs/teacher.yaml api_budget_cny (%s) < env RTF_API_BUDGET_CNY (%s)"
            % (cfg_budget, env_budget)
        )

    spend = total_spend_cny(ledger_path)
    budget = min(env_budget, cfg_budget) if env_budget > 0 else cfg_budget
    if spend + planned_cost_cny > budget:
        reasons.append(
            "cumulative spend %.4f + planned %.4f CNY exceeds budget %.4f CNY"
            % (spend, planned_cost_cny, budget)
        )

    return GateResult(ok=not reasons, reasons=reasons, spend_cny=spend, budget_cny=budget)


def append_ledger(record: dict, path: str | Path = LEDGER_PATH) -> None:
    """Append one spend record atomically (tmp + rename)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ledger = read_ledger(path)
    ledger.setdefault("records", []).append(record)
    fd, tmp = tempfile.mkstemp(dir=str(p.parent), prefix=p.name, suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        json.dump(ledger, f, indent=2)
        f.write("\n")
    os.replace(tmp, p)
