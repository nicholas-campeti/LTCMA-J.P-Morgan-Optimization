import pandas as pd
import pytest

from ltcma.mapping import clean_weights, load_proxies, map_to_proxies, ticker_weights, weights_by_category

PROX = pd.DataFrame(
    {
        "asset class": ["A", "B", "C"],
        "category": ["Equity - X", "Equity - X", "Fixed Income - Y"],
        "proxy": ["pa", "pb", "pc"],
        "ticker": ["TA", "TA", "TC"],
        "macro asset class": ["Equity", "Equity", "Fixed Income"],
        "subcategory": ["x", "x", "y"],
    }
)


def test_missing_proxy_is_an_error():
    with pytest.raises(ValueError, match="without proxy"):
        map_to_proxies(pd.Series({"A": 0.5, "Z": 0.5}), PROX)


def test_shared_ticker_is_aggregated():
    alloc = map_to_proxies(pd.Series({"A": 0.004, "B": 0.006, "C": 0.99}), PROX)
    tw = ticker_weights(alloc)
    assert tw["TA"] == pytest.approx(0.01) and tw.sum() == pytest.approx(1.0)


def test_clean_weights_noise_vs_error():
    w = clean_weights(pd.Series({"A": 0.5 + 2e-6, "B": 0.5 - 1e-7, "C": 3e-8}), 0.0, 0.5)
    assert w.sum() == pytest.approx(1.0, abs=1e-12) and w["C"] == 0.0
    with pytest.raises(ValueError, match=r"sum to 0\.992"):
        clean_weights(pd.Series({"A": 0.5, "B": 0.492}), 0.0, 0.5)


def test_categories_complete():
    alloc = map_to_proxies(pd.Series({"A": 0.3, "B": 0.2, "C": 0.5}), PROX)
    assert weights_by_category(alloc).sum() == pytest.approx(1.0)
    alloc.loc[0, "category"] = ""
    with pytest.raises(ValueError, match="without category"):
        weights_by_category(alloc)


def test_load_proxies_checks(tmp_path):
    p = tmp_path / "p.csv"
    PROX.assign(currency=["EUR", "EUR", "USD"]).to_csv(p, index=False)
    with pytest.raises(ValueError, match="not quoted in EUR"):
        load_proxies(p)
    pd.concat([PROX, PROX.iloc[[0]]]).to_csv(p, index=False)
    with pytest.raises(ValueError, match="twice"):
        load_proxies(p)
