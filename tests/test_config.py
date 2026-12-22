import pytest

from ltcma.__main__ import main
from ltcma.config import load_config


def write(tmp_path, text):
    path = tmp_path / "config/settings.yaml"
    path.parent.mkdir(exist_ok=True)
    path.write_text("years: [2021]\n" + text, encoding="utf-8")
    return path


@pytest.mark.parametrize("text, seed", [("None", None), ("null", None), ("", None), ("7", 7), ("'7'", 7)])
def test_seed_values(tmp_path, text, seed):
    assert load_config(write(tmp_path, f"optimization:\n  seed: {text}\n")).optim.seed == seed


def test_values_get_the_type_of_their_field(tmp_path):
    text = "ltcma: {psd_eps: 1e-8}\nmetrics: {start_date: 2019-12-01, end_date: None}\nrates:\n"
    cfg = load_config(write(tmp_path, text))
    assert cfg.ltcma.psd_eps == 1e-8  # YAML reads 1e-8 as text
    assert (cfg.metrics.start_date, cfg.metrics.end_date) == ("2019-12-01", None)
    assert cfg.rates.source == "ecb"


@pytest.mark.parametrize(
    "text, message",
    [
        ("optimization: {seed: abc}", "optimization.seed: abc.*settings.yaml.*whole number, or null"),
        ("optimization: {seed: -1}", "optimization.seed: -1.*minimum is 0"),
        ("optimization: {n_points: 10.5}", "optimization.n_points: 10.5.*whole number"),
        ("optimization: {n_simulations: None}", "optimization.n_simulations.*whole number"),
        ("optimization: {weight_max: high}", "optimization.weight_max: high.*a number"),
        ("optimization: {n_sims: 10}", "unknown setting 'optimization.n_sims'.*n_simulations"),
        ("metrics: {start_date: yesterday-ish}", "metrics.start_date.*a date like"),
        ("optimization: [1, 2", "settings.yaml is not written correctly"),
        ("years: 2021", "'years' is not valid"),
    ],
)
def test_wrong_values_give_a_short_message(tmp_path, text, message):
    with pytest.raises(SystemExit, match="(?s)Error: .*" + message):
        main(["run", "--config", str(write(tmp_path, text + "\n"))])
