"""Hand-computed acceptance and rejection cases for S3 and S4."""

import pytest
from submission.stretch.json_verifier import verify_json
from submission.stretch.objective_variant import dr_grpo_loss
from rlvr.objectives import aggregate_loss


@pytest.mark.parametrize('text,answer', [
    ('{"net_quantity":12}', '12'), ('{"net_quantity":-7}', '-7'),
    (' {"net_quantity":0} ', '0'),
])
def test_json_valid(text, answer):
    assert verify_json(text, answer) == 1.0


@pytest.mark.parametrize('text', [
    '{"net_quantity":11,"net_quantity":12}',
    '{"net_quantity":true}', '{"net_quantity":12.0}',
    '{"net_quantity":"12"}', '{"net_quantity":13}',
    '{"net_quantity":12,"extra":1}', '[12]', '{}',
    '{"net_quantity":NaN}', '{"net_quantity":Infinity}',
    '```json\n{"net_quantity":12}\n```',
])
def test_json_reject(text):
    assert verify_json(text, '12') == 0.0


def test_json_bool_is_not_integer_one():
    assert verify_json('{"net_quantity":true}', '1') == 0.0


def test_json_metadata_and_answer():
    assert verify_json('{"net_quantity":12}', '12', True) == 0.0
    assert verify_json('{"net_quantity":12}', '012') == 0.0
    assert verify_json('{"net_quantity":12}', '12', 0) == 0.0


def test_dr_grpo_hand_computed():
    # 2 completions, maximum length 4, masked sum = -1 + 1 + 1 + 1 = 2.
    # GRPO = (-1 + 1) / 2 = 0; DAPO = 2 / 4 = .5;
    # fixed-length aggregation = 2 / (2 * 4) = .25.
    values, mask = [[-1], [1, 1, 1]], [[1], [1, 1, 1]]
    assert dr_grpo_loss(values, mask, 4) == .25
    assert aggregate_loss(values, mask, 'grpo') == 0.0
    assert aggregate_loss(values, mask, 'dapo') == .5


def test_dr_grpo_padding_and_empty():
    assert dr_grpo_loss([[-1, 100], [1, 1, 1]], [[1, 0], [1, 1, 1]], 4) == .25
    assert dr_grpo_loss([], [], 4) == 0.0
    assert dr_grpo_loss([[]], [[]], 4) == 0.0


@pytest.mark.parametrize('values,mask,limit', [
    ([[1]], [[True]], 4), ([[float('nan')]], [[1]], 4),
    ([[1, 1]], [[1]], 4), ([[1, 1]], [[1, 1]], 1),
    ([[1]], [[1]], True),
])
def test_dr_grpo_invalid(values, mask, limit):
    with pytest.raises(ValueError):
        dr_grpo_loss(values, mask, limit)
