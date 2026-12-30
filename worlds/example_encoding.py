"""Versioned numeric example features, using only the supplied (x, y) pairs."""

ENCODINGS = ('absolute_v1', 'relative_v2')


def encode_pair(x, y, encoding='absolute_v1'):
    if encoding not in ENCODINGS:
        raise ValueError('unknown example encoding')
    # relative_v2 preserves x and represents the change y-x in the second
    # channel. Neither task name, target program nor evaluation tests are used.
    second = y if encoding == 'absolute_v1' or y is None else y-x
    return x/(1+abs(x)), 0.0 if second is None else second/(1+abs(second))
