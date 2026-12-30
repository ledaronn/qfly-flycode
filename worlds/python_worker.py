"""Isolated worker for bounded, template-generated Python; no arbitrary source input."""

import json
import sys

ACTIONS = ("INPUT", "CONST_0", "CONST_1", "ADD", "SUB", "MUL", "OUTPUT", "STOP")
PROGRAM_BUDGETS = (8, 16, 32)
STATEMENTS = {
    "INPUT": ["stack.append(x)"], "CONST_0": ["stack.append(0)"], "CONST_1": ["stack.append(1)"],
    "ADD": ["b = stack.pop()", "a = stack.pop()", "stack.append(a + b)", "if stack[-1].bit_length() > 256: return 'integer_limit'"],
    "SUB": ["b = stack.pop()", "a = stack.pop()", "stack.append(a - b)", "if stack[-1].bit_length() > 256: return 'integer_limit'"],
    "MUL": ["b = stack.pop()", "a = stack.pop()", "stack.append(a * b)", "if stack[-1].bit_length() > 256: return 'integer_limit'"],
    "OUTPUT": ["output = stack.pop()"], "STOP": ["return output"],
}


def render_python(program, max_tokens=8):
    if type(max_tokens) is not int or max_tokens not in PROGRAM_BUDGETS:
        raise ValueError("invalid_program_budget")
    if not isinstance(program, (list, tuple)) or len(program) > max_tokens:
        raise ValueError("program_limit")
    if any(type(token) is not str or token not in ACTIONS for token in program):
        raise ValueError("invalid_instruction")
    lines = ["def solve(x):", "    stack = []", "    output = None"]
    for token in program:
        lines.extend("    " + line for line in STATEMENTS[token])
    return "\n".join(lines) + "\n"


def execute(program, inputs, max_tokens=8):
    if (not isinstance(inputs, list) or not 1 <= len(inputs) <= 32
            or any(type(x) is not int or x.bit_length() > 128 for x in inputs)):
        raise ValueError("invalid_inputs")
    source = render_python(program, max_tokens)
    if "STOP" not in program:
        return [dict(status="missing_stop", output=None, steps=len(program)) for _ in inputs]
    namespace = {"__builtins__": {}}
    exec(compile(source, "<fly-python>", "exec"), namespace)
    results = []
    for x in inputs:
        try:
            value = namespace["solve"](x)
            status = "no_output" if value is None else "ok"
            if value is not None and (type(value) is not int or value.bit_length() > 256):
                value, status = None, "integer_limit"
        except IndexError:
            value, status = None, "stack_underflow"
        results.append(dict(status=status, output=value, steps=program.index("STOP")+1))
    return results


if __name__ == "__main__":
    try:
        payload = json.loads(sys.stdin.read(16385))
        result = execute(payload["program"], payload["inputs"], payload.get("max_tokens",8))
        print(json.dumps({"results": result}))
    except (ValueError, KeyError, TypeError) as error:
        print(json.dumps({"error": str(error)}))
        sys.exit(1)
