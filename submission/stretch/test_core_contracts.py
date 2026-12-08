"""Additional boundary checks beyond the public examples."""

import copy
import math
import pytest
from rlvr.data import expr_fingerprint, build_splits, zero_std_prob, select_training_ids, predict_zero_std
from rlvr.dynamic_sampling import DynamicSampler
from rlvr.metrics import pass_at_k, paired_bootstrap, summarize
from rlvr.objectives import group_advantages, aggregate_loss
from rlvr.rewards import correctness_reward
from rlvr.verifiers import parse_final_line


@pytest.mark.parametrize('expr', ['1/2', '1**2', 'True', '__import__("os")', '+1', '-(1)', '- 1', '2*- 3', '1 2', '()', '1+'])
def test_reject_invalid_expression(expr):
    with pytest.raises(ValueError):
        expr_fingerprint(expr)


def test_canonical_structure_and_literals():
    assert expr_fingerprint('003 * (07 + -4)') == expr_fingerprint('(-04+7)*3')
    assert expr_fingerprint('(1+2)+3') != expr_fingerprint('1+(2+3)')
    assert expr_fingerprint('3- 4') == '(3-4)'
    assert expr_fingerprint('3--4') == '(3--4)'


def test_split_tie_break_and_input_immutability():
    rows = [dict(id='same', family='a', expr='2+1', prompt=[{'role': 'user', 'content': 'train'}], split='train_pool'),
            dict(id='same', family='h', expr='4-2', prompt=[{'role': 'user', 'content': 'held'}], split='heldout')]
    original = copy.deepcopy(rows)
    result = build_splits(rows, ('h',))
    assert result['heldout'] == [rows[1]] and not result['train_pool']
    assert rows == original
    assert result == build_splits(rows[::-1], ('h',))


@pytest.mark.parametrize('p,g', [(True, 8), (math.nan, 8), (.5, True), (.5, 0), (-.1, 8)])
def test_probability_domains(p, g):
    with pytest.raises(ValueError):
        zero_std_prob(p, g)


def test_calibration_duplicates_and_empty_request():
    rows = [{'id': 'a', 'family': 'x', 'c': 4, 'n': 8}]
    assert select_training_ids(rows, 0) == []
    assert predict_zero_std(rows, []) == 0.0
    with pytest.raises(ValueError):
        select_training_ids(rows * 2, 1)
    with pytest.raises(ValueError):
        predict_zero_std(rows, ['a', 'a'])
    with pytest.raises(ValueError):
        predict_zero_std(rows, ['missing'])


def test_reward_multiple_eos_and_missing_eos():
    completions = [[{'content': 'Đáp số: 7'}]]
    assert correctness_reward(completions, ['7'], [[3, 9]], max_len=2, eos_token_ids=[8, 9]) == [1.0]
    assert correctness_reward(completions, ['7'], [[3, 9]], max_len=2) == [0.0]
    with pytest.raises(ValueError):
        correctness_reward(completions, ['7'], [[True]])


def test_advantage_degenerate_and_masked_losses():
    assert group_advantages([2, 2], 2, eps=0) == ([0.0, 0.0], 1.0)
    assert group_advantages([1, 2], 1, scale='none') == ([0.0, 0.0], 1.0)
    assert aggregate_loss([[100], []], [[0], []], 'grpo') == 0.0
    assert aggregate_loss([[100], []], [[0], []], 'dapo') == 0.0


def test_dynamic_offer_atomicity_and_take_copy():
    sampler = DynamicSampler(need=2, max_rounds=1)
    with pytest.raises(ValueError):
        sampler.offer([[0, 1], [math.inf, 0]])
    assert sampler.rounds == sampler.groups_generated == 0
    assert sampler.offer([[1, 1], [0, 1]]) == [1]
    plan = sampler.take()
    assert plan['kept'] == [1] and plan['filled'] == [0]
    plan['kept'].clear()
    assert sampler.take()['kept'] == [1]


def test_bootstrap_singleton_strata():
    assert paired_bootstrap({'a': .5, 'b': .75}, {'a': .25, 'b': .5}, {'a': 'x', 'b': 'y'}, iters=1) == (.25, .25, .25)
    assert pass_at_k(100, 0, 4) == 0.0
    assert pass_at_k(100, 100, 4) == 1.0
    with pytest.raises(ValueError):
        paired_bootstrap({'a': 1}, {'b': 1}, {'a': 'x'})


def test_summary_rejects_duplicate_greedy_and_oversized_k():
    row = dict(checkpoint='dapo', family='a', id='x', sample_idx=0, greedy=False,
               formatted=True, truncated=False, correct=1, length=1)
    greedy = dict(row, greedy=True, sample_idx=1)
    assert summarize([row, greedy], (1,))['dapo']['pass_at_1'] == 1.0
    with pytest.raises(ValueError):
        summarize([row, greedy, dict(greedy, sample_idx=2)], (1,))
    with pytest.raises(ValueError):
        summarize([row, greedy], (4,))


def test_final_line_invisible_suffix_and_duplicate_bad_label():
    assert parse_final_line('Đáp số: 7\u200b') is None
    assert parse_final_line('  Đáp số: +7\nĐáp số: 7') is None
    assert parse_final_line('7 + 0 = 7\nĐáp số: 7\n\t') == 7
