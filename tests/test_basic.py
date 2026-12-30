from flycore import FlyCore


def test_flycore_exists():
    agent = FlyCore()
    assert agent is not None


def test_reset_returns_none():
    agent = FlyCore()
    assert agent.reset() is None
