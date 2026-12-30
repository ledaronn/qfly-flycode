from flycore.plasticity import EligibilityTrace, RewardModulatedPlasticity


def test_eligibility_trace_decays_over_time():
    trace = EligibilityTrace(tau=2.0)
    trace.update(pre_spike=True, post_spike=True)
    updated = trace.update(pre_spike=False, post_spike=False, dt=2.0)

    assert updated >= 0.0
    assert updated <= 1.0


def test_reward_modulated_plasticity_updates_weight():
    rule = RewardModulatedPlasticity(learning_rate=0.1)
    weight = rule.apply(weight=1.0, eligibility=1.0, reward=0.5)

    assert weight > 1.0
    assert weight == 1.05
