"""Python tasks with explicitly versioned numeric example features."""

from .python_world import PythonCodeWorld
from .example_encoding import encode_pair, ENCODINGS


class EncodedWorld(PythonCodeWorld):
    def __init__(self, *args, encoding='absolute_v1', **kwargs):
        if encoding not in ENCODINGS:raise ValueError('unknown example encoding')
        self.encoding=encoding
        super().__init__(*args, **kwargs)

    def observe(self):
        observation=super().observe()
        for i,(x,y) in enumerate(self.task.examples):
            observation[5+2*i:7+2*i]=encode_pair(x,y,self.encoding)
        return observation
