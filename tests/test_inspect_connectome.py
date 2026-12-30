import json

from experiments.inspect_connectome import histogram_summary, inspect, main, weight_histogram
from flycore.connectome_data import ConnectomeArchive


def test_health_report_matches_fixture_archive(archive_folder, tmp_path):
    report = inspect(archive_folder, verify=True)
    assert report["num_neurons"] == 4 and report["num_edges"] == 4
    assert report["isolated_neurons"] == 1 and report["self_edges"] == 1
    assert report["neurons_missing_nt_record"] == 1
    # Edge synapse counts: 5, 3, 1, 6
    assert report["edge_weight"]["min"] == 1 and report["edge_weight"]["max"] == 6
    assert report["edge_weight"]["median"] == 4.0 and report["edge_weight"]["count"] == 4
    assert report["edge_weight"]["top_values"] == {"1": 1, "3": 1, "5": 1, "6": 1}
    # Neuron order 10, 20, 40, 60: out degrees 1, 2, 1, 0; in degrees 1, 1, 2, 0
    assert report["out_degree"]["max"] == 2 and report["out_degree"]["zeros"] == 1
    assert report["in_degree"]["max"] == 2 and report["in_degree"]["zeros"] == 1
    assert report["out_synapses"]["max"] == 9 and report["in_synapses"]["max"] == 7
    population = report["population"]
    assert population["transmitters"] == {"acetylcholine": 1, "gaba": 1, "missing": 1, "unclear": 1}
    assert population["neurons_with_known_sign"] == 2 and population["neurons_with_unknown_sign"] == 2
    assert population["connected_neurons_with_unknown_sign"] == 1
    assert population["superclass"]["cb_intrinsic"]["neurons"] == 2
    assert population["superclass"]["cb_intrinsic"]["known_sign"] == 2
    assert population["superclass"]["cb_sensory"]["connected"] == 0
    assert population["soma_side"] == {"L": 1, "R": 2, "M": 1}
    assert population["top_types"] == {"A": 1, "B": 1, "D": 1, "F": 1}


def test_histogram_summary_is_exact_for_streamed_batches(archive_folder):
    archive = ConnectomeArchive(archive_folder)
    histogram = weight_histogram(archive)
    assert histogram.tolist() == [0, 1, 0, 1, 0, 1, 1]
    summary = histogram_summary(histogram)
    assert summary["mean"] == 15 / 4 and summary["percentiles"]["50"] == 4.0
    assert summary["percentiles"]["25"] == 2.5 and summary["min"] == 1 and summary["max"] == 6
    assert histogram_summary(histogram * 0) == dict(count=0)


def test_cli_writes_report_file(archive_folder, tmp_path, capsys):
    output = tmp_path / "health.json"
    main([str(archive_folder), "--output", str(output), "--top", "2"])
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["num_edges"] == 4 and len(report["population"]["top_types"]) == 2
    assert "neurons_with_unknown_sign" in capsys.readouterr().out
