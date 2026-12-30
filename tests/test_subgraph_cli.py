"""End-to-end: a subgraph config drives train_flylang and benchmark_learning."""

import json

import pytest
import yaml

from experiments.benchmark_learning import main as benchmark_main
from experiments.preprocess_connectome import preprocess
from experiments.train_flylang import main as train_main
from tests.conftest import write_raw_dataset

MAX_TOKENS = 2
OBSERVATION = 1 + 4 + 6 + MAX_TOKENS + 8  # CodeWorld.observation_size for 8 FlyLang actions
INPUTS = list(range(1000, 1000 + 2 * OBSERVATION))
ACTIONS = list(range(2000, 2008))


@pytest.fixture
def subgraph_config(tmp_path):
    ids = INPUTS + ACTIONS
    annotations = dict(bodyId=ids, status=["Traced"] * len(ids), type=["T"] * len(ids),
                       instance=["T_L"] * len(ids), superclass=["cb_intrinsic"] * len(ids),
                       somaSide=["L"] * len(ids), ignored=[0.0] * len(ids))
    transmitters = dict(body=ids, consensus_nt=["acetylcholine"] * len(ids),
                        predicted_nt_confidence=[0.9] * len(ids), other=[0] * len(ids))
    pre = [src for src in INPUTS for _ in ACTIONS]
    post = [dst for _ in INPUTS for dst in ACTIONS]
    connections = dict(body_pre=pre, body_post=post, weight=[3] * len(pre))
    raw = write_raw_dataset(tmp_path / "raw", annotations=annotations, transmitters=transmitters,
                            connections=connections, chunksize=64)
    preprocess(raw, tmp_path / "archive")
    config = tmp_path / "subgraph.yaml"
    config.write_text(yaml.safe_dump(dict(
        archive="archive", neurons=dict(ids=ids), transmitter_signs=dict(acetylcholine=1),
        unknown_transmitters="reject", weight_scale=0.25, input_neurons=INPUTS, action_neurons=ACTIONS,
    )), encoding="utf-8")
    world_config = tmp_path / "config.yaml"
    world_config.write_text(yaml.safe_dump(dict(world=dict(max_tokens=MAX_TOKENS, curriculum_stage=0))),
                            encoding="utf-8")
    return config, world_config


def test_train_flylang_uses_subgraph_and_records_projection(subgraph_config, tmp_path):
    config, world_config = subgraph_config
    output = tmp_path / "run"
    summaries = train_main(["--config", str(world_config), "--episodes", "2", "--seed", "1",
                            "--subgraph", str(config), "--output", str(output)])
    summary = summaries["original"]
    assert summary["graph_source"].endswith("archive")
    assert summary["graph_projection"]["retained_edges"] == len(INPUTS) * len(ACTIONS)
    assert summary["graph_projection"]["weight_scale"] == 0.25
    assert summary["graph_projection"]["input_neurons"] == INPUTS
    projection = json.loads((output / "graph_projection.json").read_text(encoding="utf-8"))
    assert projection["subgraph_config"].endswith("subgraph.yaml")
    assert (output / "original" / "last.npz").is_file()


def test_subgraph_cannot_be_combined_with_csv_mappings(subgraph_config, tmp_path):
    config, world_config = subgraph_config
    with pytest.raises(SystemExit):
        train_main(["--config", str(world_config), "--episodes", "1", "--subgraph", str(config),
                    "--connectome", "edges.csv", "--output", str(tmp_path / "x")])


def test_benchmark_uses_subgraph_for_every_condition(subgraph_config, tmp_path):
    config, world_config = subgraph_config
    output = tmp_path / "bench"
    report = benchmark_main(["--config", str(world_config), "--stages", "0", "--seeds", "1", "--episodes", "2",
                             "--eval-episodes", "2", "--conditions", "original", "frozen",
                             "--subgraph", str(config), "--output", str(output)])
    assert {run["graph_source"] for run in report["runs"]} == {str((tmp_path / "archive").resolve())}
    assert (output / "graph_projection.json").is_file()
    assert (output / "stage-0" / "seed-1" / "frozen" / "summary.json").is_file()
