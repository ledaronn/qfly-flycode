from collections import deque

import pytest

from experiments.zvoltage_budget_study import select_replay_entry


def test_select_replay_entry_round_robins_buffer_deterministically():
    buf = deque(['ep10', 'ep20', 'ep30'], maxlen=8)
    assert select_replay_entry(buf, 0, 0) == 'ep10'
    assert select_replay_entry(buf, 0, 1) == 'ep20'
    assert select_replay_entry(buf, 1, 0) == 'ep20'
    assert select_replay_entry(buf, 2, 1) == 'ep10'
    with pytest.raises(ValueError):
        select_replay_entry(deque(), 0, 0)
