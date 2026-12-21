import pandas as pd

from insightrag.demo.retail import generate_tables


def _monthly_region(t):
    s = t["sales"].merge(t["stores"][["store_id", "region_id"]], on="store_id")
    s["month"] = s["sale_date"].str[:7]
    return s.groupby(["region_id", "month"])["revenue"].sum()


def test_generation_is_deterministic():
    a, b = generate_tables(), generate_tables()
    pd.testing.assert_frame_equal(a["sales"], b["sales"])


def test_planted_reno_outage_is_visible():
    m = _monthly_region(generate_tables())
    west_aug, west_jul = m[(4, "2025-08")], m[(4, "2025-07")]
    assert west_aug < 0.65 * west_jul
    # Other regions are not hit
    assert m[(1, "2025-08")] > 0.95 * m[(1, "2025-07")]


def test_lakeline_has_no_sales_before_opening():
    s = generate_tables()["sales"]
    assert s[(s.store_id == 204) & (s.sale_date < "2025-06-15")].empty
    assert not s[(s.store_id == 204) & (s.sale_date >= "2025-06-15")].empty


def test_loomcraft_return_spike():
    t = generate_tables()
    r = t["returns"]
    jeans = r[r.product_id.isin([4001, 4002])]
    spring = jeans[(jeans.purchase_date >= "2025-03-24") & (jeans.purchase_date <= "2025-05-10")].units_returned.sum()
    autumn = jeans[(jeans.purchase_date >= "2025-09-01") & (jeans.purchase_date <= "2025-10-17")].units_returned.sum()
    assert spring > 4 * autumn
