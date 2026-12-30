"""Bounded research shaping from training-test integer output errors only."""

from dataclasses import replace

from .python_world import PythonEvaluator


def shape_evaluation(evaluation,cases):
    cases=tuple(cases)
    if len(cases)!=len(evaluation.results) or not cases:
        raise ValueError('matching nonempty cases required')
    if not evaluation.executable:return evaluation
    outputs=[row['output'] for row in evaluation.results]
    targets=[target for _,target in cases]
    if any(type(v) is not int for v in outputs+targets):raise ValueError('integer outputs/targets required')
    proximity=sum(1/(1+abs(output-target)) for output,target in zip(outputs,targets))/len(cases)
    # At most +.1; every incorrect case still gives a strictly negative reward.
    reward=evaluation.reward if evaluation.success else evaluation.reward+.1*proximity
    if not evaluation.success and reward>=0:raise ValueError('incorrect program must retain negative reward')
    return replace(evaluation,reward=reward,output_proximity=proximity)


class DistancePythonEvaluator(PythonEvaluator):
    def evaluate(self,program,task,*,generation_limited=False,hidden=False):
        base=super().evaluate(program,task,generation_limited=generation_limited,hidden=hidden)
        # Hidden targets never provide training reward or feedback.
        return base if hidden else shape_evaluation(base,task.tests)
