from __future__ import annotations

from dataclasses import replace

import pytest

from quant.proposer_report import render_proposer_report
from quant.proposer_trial import evaluate_proposer_study
from quant.proposer_trial_test import DECLARATION, _study


def test_no_benefit_is_written_down_with_its_reason() -> None:
    text = render_proposer_report(DECLARATION, evaluate_proposer_study(DECLARATION, _study(0, 1, 0)))
    assert "Decision: **do_not_build**. Reason: no measurable benefit" in text
    assert f"- sha256: `{DECLARATION.sha256}`" in text
    assert "| model | 10 | 10 | 0 | 0 | 10000 | $2.50 | n/a |" in text
    assert "| human | 10 | 10 | 1 | 1/10 | 0 | $0 | $0 |" in text
    assert "| human | -1/10 | 1 |" in text
    assert "no claim of profitability" in text


def test_adoption_records_cost_per_validated_result() -> None:
    text = render_proposer_report(DECLARATION, evaluate_proposer_study(DECLARATION, _study(8, 1, 0)))
    assert "Decision: **adopt**." in text
    assert "| model | 10 | 10 | 8 | 4/5 | 10000 | $2.50 | $0.3125 |" in text
    assert "| random | 4/5 | 0.0003572 |" in text


def test_a_report_from_another_declaration_is_rejected() -> None:
    report = evaluate_proposer_study(DECLARATION, _study(0, 1, 0))
    with pytest.raises(ValueError, match="different study declaration"):
        render_proposer_report(replace(DECLARATION, trials_per_arm=11), report)


def test_an_edited_decision_is_rejected() -> None:
    report = evaluate_proposer_study(DECLARATION, _study(0, 1, 0))
    with pytest.raises(ValueError, match="does not follow"):
        render_proposer_report(DECLARATION, replace(report, decision="adopt"))


def test_a_dropped_comparison_is_rejected() -> None:
    report = evaluate_proposer_study(DECLARATION, _study(8, 1, 0))
    with pytest.raises(ValueError, match="one comparison per control"):
        render_proposer_report(DECLARATION, replace(report, comparisons=report.comparisons[:1]))
