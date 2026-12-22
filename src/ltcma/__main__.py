"""Command line:

python -m ltcma demo          try everything on made-up data (no downloads, no accounts)
python -m ltcma run           the same on your own data, in the folder real_data
python -m ltcma report        write the report of a saved run again, without new simulations
python -m ltcma sensitivity   how the weights change with tau
"""

from __future__ import annotations

import argparse
import logging
import sys
import webbrowser
from dataclasses import replace
from pathlib import Path


def run(cfg) -> Path:
    """Full pipeline; returns the path of the HTML report."""
    from ltcma import io, pipeline
    from ltcma.viz.report import write_report

    inputs = pipeline.load_inputs(cfg)
    results = pipeline.run_all_years(cfg, inputs)
    bt = pipeline.backtest(results, inputs, cfg)
    metrics = pipeline.run_metrics(bt, inputs, cfg)
    out = io.save_run(cfg, results, bt, metrics)
    report = write_report(io.load_run(out))
    print(metrics.summary().to_string())
    print(f"\nReport: {report}")
    return report


def rebuild_report(folder: Path) -> Path:
    """`folder` is one run or an `outputs` folder: in that case the latest run is used."""
    from ltcma import io
    from ltcma.viz.report import write_report

    if not (folder / "run_info.json").exists():
        runs = sorted(p.parent for p in folder.glob("*/metrics_returns.parquet"))
        if not runs:
            raise FileNotFoundError(f"No saved run in {folder.resolve()}")
        folder = runs[-1]
    report = write_report(io.load_run(folder))
    print(f"Report: {report}")
    return report


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        prog="python -m ltcma", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("-v", "--verbose", action="store_true", help="show the details of every step")
    sub = ap.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("demo", parents=[common], help="try everything on made-up data")
    d.add_argument("--folder", default="demo", help="where to write the demo project (default: demo)")
    d.add_argument("--reset", action="store_true", help="restore the initial demo settings and data")
    r = sub.add_parser("run", parents=[common], help="optimise, backtest and write the report")
    r.add_argument("--n-sim", type=int, help="number of simulations (fewer = faster, noisier)")
    r.add_argument("--tau", type=float, help="uncertainty on expected returns")
    b = sub.add_parser("report", parents=[common], help="write the report of a saved run again")
    b.add_argument(
        "folder", nargs="?", type=Path, default=Path("real_data/outputs"), help="default: the latest real run"
    )
    s = sub.add_parser("sensitivity", parents=[common], help="weights by category for several tau")
    s.add_argument("--taus", type=float, nargs="+", default=[1.0, 1 / 5, 1 / 10, 1 / 15])
    for p in (r, s):
        p.add_argument("--config", default="real_data/config/settings.yaml")
    for p in (d, r, b):
        p.add_argument("--open", action="store_true", help="open the report in the browser")
    a = ap.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if a.verbose else logging.WARNING, format="%(levelname)s: %(message)s"
    )
    from ltcma import pipeline
    from ltcma.config import load_config

    try:
        if a.cmd == "sensitivity":
            cfg = load_config(a.config)
            table = pipeline.tau_sensitivity(cfg, a.taus)
            print(table.round(3).to_string())
            cfg.paths.outputs.mkdir(parents=True, exist_ok=True)
            table.to_csv(cfg.paths.outputs / "tau_sensitivity.csv")
            print(f"\nSaved in {cfg.paths.outputs / 'tau_sensitivity.csv'}")
            return
        if a.cmd == "report":
            report = rebuild_report(a.folder)
        elif a.cmd == "demo":
            from ltcma.demo import build_demo_project

            report = run(load_config(build_demo_project(a.folder, reset=a.reset)))
        else:
            cfg = load_config(a.config)
            changes = {"n_simulations": a.n_sim, "tau": a.tau}
            changes = {k: v for k, v in changes.items() if v is not None}
            report = run(replace(cfg, optim=replace(cfg.optim, **changes)))
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        if a.verbose:
            raise
        sys.exit(f"Error: {e}\n(add -v for the details)")
    if a.open:
        webbrowser.open(report.resolve().as_uri())


if __name__ == "__main__":
    main()
