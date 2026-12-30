from __future__ import annotations

from typing import Any, Dict, List


class FlyLangVM:
    """Integer stack VM with explicit execution and memory limits."""

    ACTIONS = ("INPUT", "CONST_0", "CONST_1", "ADD", "SUB", "MUL", "OUTPUT", "STOP")
    VALID_OPS = frozenset(ACTIONS)

    def run(
        self, program: List[str], input_value: int = 0, max_steps: int = 64,
        *, max_stack: int = 32, max_program_length: int = 64,
        max_integer_bits: int = 256,
    ) -> Dict[str, Any]:
        for name, value in (("max_steps", max_steps), ("max_stack", max_stack),
                            ("max_program_length", max_program_length),
                            ("max_integer_bits", max_integer_bits)):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        stack: List[int] = []
        output = None
        steps = 0
        syntax_valid = False

        def result(status, error=None, halted=False):
            return {
                "valid": status == "ok" and output is not None,
                "syntax_valid": syntax_valid, "halted": halted,
                "output": output, "steps": steps, "status": status, "error": error,
            }

        if len(program) > max_program_length:
            return result("program_limit", "Max program length reached")
        # Check even unreachable tokens after STOP.
        for instruction in program:
            if not isinstance(instruction, str) or instruction not in self.VALID_OPS:
                return result("invalid_instruction", f"Unknown instruction: {instruction}")
        syntax_valid = True
        if type(input_value) is not int or input_value.bit_length() > max_integer_bits:
            return result("integer_limit", "Input exceeds integer limit")

        for instruction in program:
            if steps >= max_steps:
                return result("timeout", "Max steps reached")
            steps += 1
            if instruction == "STOP":
                return result("ok" if output is not None else "no_output",
                              None if output is not None else "No output", halted=True)
            if instruction in ("INPUT", "CONST_0", "CONST_1"):
                if len(stack) >= max_stack:
                    return result("stack_overflow", "Max stack depth reached")
                stack.append(input_value if instruction == "INPUT" else int(instruction[-1]))
            elif instruction in ("ADD", "SUB", "MUL"):
                if len(stack) < 2:
                    return result("stack_underflow", f"{instruction} requires 2 values")
                b, a = stack.pop(), stack.pop()
                value = a + b if instruction == "ADD" else a - b if instruction == "SUB" else a * b
                if value.bit_length() > max_integer_bits:
                    return result("integer_limit", "Arithmetic exceeds integer limit")
                stack.append(value)
            elif instruction == "OUTPUT":
                if not stack:
                    return result("stack_underflow", "OUTPUT requires a value")
                output = stack.pop()

        return result("missing_stop", "Program did not halt cleanly")


__all__ = ["FlyLangVM"]
