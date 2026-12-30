import numpy as np

from flycore.flylang import FlyLangVM
from flycore.io import ActionDecoder, InputEncoder


def test_flylang_identity_program_runs():
    vm = FlyLangVM()
    result = vm.run(["INPUT", "OUTPUT", "STOP"], input_value=7)

    assert result["valid"] is True
    assert result["output"] == 7
    assert result["error"] is None


def test_flylang_increment_program_runs():
    vm = FlyLangVM()
    result = vm.run(["INPUT", "CONST_1", "ADD", "OUTPUT", "STOP"], input_value=9)

    assert result["valid"] is True
    assert result["output"] == 10


def test_input_encoder_and_action_decoder_round_trip():
    encoded = InputEncoder.encode_value(5, width=8)
    decoded = ActionDecoder.decode(np.array([0.1, 0.8, 0.1]), ["A", "B", "C"])

    assert len(encoded) == 8
    assert encoded.sum() > 0
    assert decoded == "B"
