import pandas as pd
import pytest

from ltcma.data.universe import UniverseSpec, proxy_availability, select_universe

PROX = pd.DataFrame(
    {"asset class": ["A", "B", "C"], "ticker": ["TA", "TB", "TC"], "inception_date": ["", "", "2018-01-02"]}
)
FIRST = pd.Series(
    {"TA": pd.Timestamp("2015-01-01"), "TB": pd.Timestamp("2021-03-01"), "TC": pd.Timestamp("2021-06-01")}
)


def test_availability_rule():
    av = proxy_availability(PROX, FIRST)
    assert av["C"] == pd.Timestamp("2018-01-02")  # inception_date overrides the CSV
    spec = UniverseSpec(structural={"Cash": "test"})
    u = select_universe(2021, ["A", "B", "C", "Cash"], spec, PROX, av, pd.Timestamp("2020-12-01"))
    assert u.included == ["A", "C"] and list(u.unavailable) == ["B"] and u.structural == ["Cash"]
    u = select_universe(2022, ["A", "B", "C", "Cash"], spec, PROX, av, pd.Timestamp("2021-12-01"))
    assert u.included == ["A", "B", "C"]


def test_asset_without_proxy_or_exclusion_is_an_error():
    with pytest.raises(ValueError, match="neither structurally excluded"):
        select_universe(
            2021,
            ["A", "New"],
            UniverseSpec({}),
            PROX,
            proxy_availability(PROX, FIRST),
            pd.Timestamp("2020-12-01"),
        )
