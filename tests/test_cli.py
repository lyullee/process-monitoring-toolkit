import json
from process_monitoring.cli import main


def test_cli_discovery_lists_actual_registry(capsys):
    assert main(["list"]) == 0
    names = {item["name"] for item in json.loads(capsys.readouterr().out)}
    assert {"bounds", "diffusion", "deep_graph_infomax", "isolation_forest"} <= names


def test_cli_fit_and_score_round_trip_with_explicit_units(tmp_path):
    csv = tmp_path / "input.csv"
    csv.write_text("time_s,PT\n0,1\n1,2\n2,8\n", encoding="utf-8")
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "schema": "process-monitoring.monitor.v1",
                "detector": "bounds",
                "parameters": {"upper": 5},
                "threshold": 0,
            }
        ),
        encoding="utf-8",
    )
    model = tmp_path / "models" / "monitor.pkl"
    result = tmp_path / "results" / "scores.json"
    common = ["--time-column", "time_s", "--channels", "PT", "--units", "Pa"]
    assert (
        main(
            [
                "fit",
                "--config",
                str(config),
                "--train",
                str(csv),
                "--out",
                str(model),
                *common,
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "score",
                "--model",
                str(model),
                "--input",
                str(csv),
                "--out",
                str(result),
                *common,
            ]
        )
        == 0
    )
    assert json.loads(result.read_text())["alarms"] == [False, False, True]
