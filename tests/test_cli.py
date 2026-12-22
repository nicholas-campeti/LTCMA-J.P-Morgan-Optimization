import pytest

from ltcma.__main__ import main
from ltcma.config import load_config
from ltcma.demo import build_demo_project


def test_demo_writes_a_report(tmp_path, capsys):
    main(["demo", "--folder", str(tmp_path / "demo")])
    (report,) = (tmp_path / "demo/outputs").glob("*/report.html")
    html = report.read_text(encoding="utf-8")
    assert "made-up data" in html and "Benchmark Sharpe Ratio" in html and "ETF weights" in html
    assert "100 simulations, 5,000 simulated portfolios" in html  # all of them, for every year
    assert "Shared time" not in html  # static charts, no animation
    assert "sharpe" in capsys.readouterr().out


@pytest.mark.parametrize("command", ["demo", "run"])
def test_edited_settings_are_used(tmp_path, monkeypatch, command):
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / {"demo": "demo", "run": "real_data"}[command]
    settings = build_demo_project(folder)
    initial = settings.read_text(encoding="utf-8")
    edited = initial.replace("n_points: 50", "n_points: 7").replace("n_simulations: 100", "n_simulations: 25")
    settings.write_text(edited, encoding="utf-8")
    main([command])
    assert settings.read_text(encoding="utf-8") == edited
    (report,) = (folder / "outputs").glob("*/report.html")
    assert "25 simulations, 175 simulated portfolios" in report.read_text(encoding="utf-8")
    build_demo_project(folder, reset=True)
    assert settings.read_text(encoding="utf-8") == initial


def test_report_is_rebuilt_from_a_saved_run(tmp_path, capsys):
    demo = tmp_path / "demo"
    main(["demo", "--folder", str(demo)])
    (report,) = (demo / "outputs").glob("*/report.html")
    before = capsys.readouterr().out
    report.unlink()
    for name in ("data", "config"):  # only the saved run is needed
        (demo / name).rename(tmp_path / name)
    main(["report", str(demo / "outputs")])
    assert report.exists() and str(report) in before
    with pytest.raises(SystemExit, match="No saved run"):
        main(["report", str(tmp_path / "data")])


def test_missing_data_gives_a_readable_error(tmp_path):
    (tmp_path / "config").mkdir()
    (tmp_path / "config/settings.yaml").write_text("years: [2021]\n")
    with pytest.raises(SystemExit, match="Error: "):
        main(["run", "--config", str(tmp_path / "config/settings.yaml")])


def test_run_uses_real_data_by_default(tmp_path, monkeypatch, capsys):
    build_demo_project(tmp_path / "real_data")  # same layout as the demo
    monkeypatch.chdir(tmp_path)
    main(["run", "--n-sim", "10"])
    assert len(list((tmp_path / "real_data/outputs").glob("*/report.html"))) == 1
    assert sorted(p.name for p in tmp_path.iterdir()) == ["real_data"]


def test_missing_settings_and_env_in_the_main_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match="main folder"):
        main(["run"])
    monkeypatch.setenv("FRED_API_KEY", "")  # restored after the test
    monkeypatch.delenv("FRED_API_KEY")
    (tmp_path / ".env").write_text("FRED_API_KEY=abc\n")
    assert load_config(build_demo_project(tmp_path / "real_data")).fred_api_key == "abc"
