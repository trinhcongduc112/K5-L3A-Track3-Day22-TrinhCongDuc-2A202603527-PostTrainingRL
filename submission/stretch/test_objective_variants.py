"""Test S4: ví dụ tính tay cho Dr. GRPO và GSPO. python -m pytest submission/stretch -q"""

import math

import pytest

from rlvr.objectives import aggregate_loss, group_advantages
from submission.stretch.objective_variants import (dr_grpo_advantages, dr_grpo_aggregate,
                                                   per_token_weight, sequence_ratio)

TOKENS, MASK = [[-1], [1, 1, 1, 5]], [[1], [1, 1, 1, 0]]


def test_toy_three_aggregations_by_hand():
    assert aggregate_loss(TOKENS, MASK, "grpo") == 0.0
    assert aggregate_loss(TOKENS, MASK, "dapo") == 0.5
    assert dr_grpo_aggregate(TOKENS, MASK, 4) == 0.25   # (−1+1+1+1)/(2·4)


def test_dr_grpo_empty_and_validation():
    assert dr_grpo_aggregate([], [], 4) == 0.0
    assert dr_grpo_aggregate([[3], []], [[0], []], 4) == 0.0
    with pytest.raises(ValueError):
        dr_grpo_aggregate([[1, 1, 1, 1, 1]], [[1] * 5], 4)
    with pytest.raises(ValueError):
        dr_grpo_aggregate(TOKENS, MASK, 0)


def test_dr_grpo_advantage_no_std_scaling():
    # Nhóm [1,0,0,1]: GRPO chia std mẫu ≈0.577 -> ±0.866; Dr.GRPO chỉ trừ mean -> ±0.5.
    values, frac = dr_grpo_advantages([1, 0, 0, 1], 4)
    assert values == [0.5, -0.5, -0.5, 0.5] and frac == 0.0
    # Nhóm khó [1,0,0,0,0,0,0,0]: GRPO phóng đại advantage của mẫu đúng lên ≈2.47, Dr.GRPO giữ 0.875.
    grpo, _ = group_advantages([1, 0, 0, 0, 0, 0, 0, 0], 8)
    dr, _ = dr_grpo_advantages([1, 0, 0, 0, 0, 0, 0, 0], 8)
    assert grpo[0] == pytest.approx(0.875 / (math.sqrt(1 / 8) + 1e-4))
    assert dr[0] == 0.875


def test_length_bias_by_hand():
    # Hai completion sai (advantage âm) dài 10 và 100 token, L_max = 128.
    grpo = per_token_weight([10, 100], "grpo")
    assert grpo == [pytest.approx(1 / 20), pytest.approx(1 / 200)]   # completion dài bị phạt nhẹ hơn 10 lần/token
    assert per_token_weight([10, 100], "dapo") == [1 / 110, 1 / 110]
    assert per_token_weight([10, 100], "dr_grpo", 128) == [1 / 256, 1 / 256]


def test_gspo_sequence_ratio_by_hand():
    # log-ratio token [ln 1.5, ln 1.0] -> ratio chuỗi = sqrt(1.5) ≈ 1.2247 (trung bình hình học).
    assert sequence_ratio([math.log(1.5), 0.0]) == pytest.approx(math.sqrt(1.5))
    assert sequence_ratio([0.0, 0.0, 0.0]) == 1.0
    with pytest.raises(ValueError):
        sequence_ratio([])
