"""Task-independent curriculum: one literal or one binary Python expression."""

import numpy as np

from .example_world import EncodedWorld


class ExpressionWorld(EncodedWorld):
    """Only expression structure is constrained; operands/operators are sampled.

    All tasks share the same mask. No test targets or task labels enter it.
    OUTPUT and STOP are forced when the expression is complete; this syntax
    aid is reported separately from learned arithmetic success.
    """

    def action_mask(self):
        if self.done():raise RuntimeError('episode has ended')
        mask=np.zeros(len(self.actions),dtype=bool)
        if 'OUTPUT' in self.program:
            mask[self.actions.index('STOP')]=True
        elif any(t in ('ADD','SUB','MUL') for t in self.program):
            mask[self.actions.index('OUTPUT')]=True
        elif len(self.program)==2:
            for t in ('ADD','SUB','MUL'):mask[self.actions.index(t)]=True
        else:
            for t in ('INPUT','CONST_0','CONST_1'):mask[self.actions.index(t)]=True
            if self.program:mask[self.actions.index('OUTPUT')]=True
        return mask
