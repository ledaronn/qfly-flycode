import numpy as np

from flycore.neural_history import NeuralHistory
from flycore.neural_interactions import interaction_features


def test_neural_products_use_current_and_first_and_are_read_only():
    history=NeuralHistory()
    first=np.arange(8)/10;current=first[::-1].copy()
    history.push(first);history.push(current)
    context=interaction_features(history)
    same=interaction_features(history,'self')
    assert context.shape==(88,) and np.all((context>=0)&(context<=1))
    np.testing.assert_array_equal(context[:24],same[:24])
    np.testing.assert_allclose(context[24:].reshape(8,8),np.outer(current,first))
    np.testing.assert_allclose(same[24:].reshape(8,8),np.outer(current,current))
    context[:]=0
    np.testing.assert_array_equal(history.first,first)
    history.reset()
    assert not interaction_features(history).any()
