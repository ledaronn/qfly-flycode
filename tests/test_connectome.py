from pathlib import Path

import pytest

from flycore.connectome import ConnectomeGraph, load_connectome_csv


def test_load_connectome_csv_creates_graph(tmp_path: Path):
    csv_path = tmp_path / "edges.csv"
    csv_path.write_text(
        "src,dst,weight,sign\n"
        "1,2,1.5,1\n"
        "2,3,-0.7,-1\n"
        "3,1,0.2,1\n",
        encoding="utf-8",
    )

    graph = load_connectome_csv(csv_path)

    assert isinstance(graph, ConnectomeGraph)
    assert graph.num_neurons == 3
    assert graph.num_edges == 3
    assert graph.neuron_ids == [1, 2, 3]
    assert graph.edges[0] == (1, 2, 1.5, 1)
    assert graph.adjacency[1][0] == (2, 1.5, 1)


def test_connectome_graph_rejects_invalid_rows(tmp_path: Path):
    csv_path = tmp_path / "broken.csv"
    csv_path.write_text(
        "src,dst,weight,sign\n"
        "1,2,1.0,1\n"
        "2,invalid,0.5,1\n",
        encoding="utf-8",
    )

    try:
        load_connectome_csv(csv_path)
    except ValueError as exc:
        assert "invalid" in str(exc)
    else:
        raise AssertionError("Expected ValueError for invalid connection row")


@pytest.mark.parametrize("weight,sign", [("nan", "1"), ("inf", "1"), ("1", "0")])
def test_connectome_rejects_nonfinite_weights_and_invalid_signs(tmp_path, weight, sign):
    path = tmp_path / "invalid.csv"
    path.write_text(f"src,dst,weight,sign\n1,2,{weight},{sign}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 2"):
        load_connectome_csv(path)
