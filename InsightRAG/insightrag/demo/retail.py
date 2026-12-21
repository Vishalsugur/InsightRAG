"""Generate the BrightCart Retail demo pack.

BrightCart is a fictional retailer. The data is synthetic but realistic, and it
has *planted causes*: events described in the business documents that leave a
visible mark in the numbers. This lets the agent (and the eval set) check that
it explains *why* something happened, not just *what* happened.

Planted events (all in 2025):
- Feb 10-12  East winter storm: East stores closed or nearly empty for 3 days.
- Mar 24 - May 10  Loomcraft denim sizing defect: jeans return rate jumps ~7x.
- Apr 5-15   "Spring Home Refresh" promotion: Home 10% off.
- Jun 15     Austin Lakeline store opens (South); no sales before that date.
- Aug 1-20   "Back to School" promotion: Electronics and Apparel 15% off.
- Aug 4-29   Reno distribution center outage: West stores lose ~55% of volume.
- Oct 1 ->   Home price-match program: Home prices -10%, units +15%.
- Nov 20 - Dec 2  "Holiday Tech Days": Electronics 25% off, units ~2.6x.
"""
from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
START, END = date(2025, 1, 1), date(2025, 12, 31)
DOCS_DIR = Path(__file__).parent / "retail_docs"

REGIONS = [
    (1, "North", "Dana Whitfield"),
    (2, "South", "Marcus Reyes"),
    (3, "East", "Priya Nair"),
    (4, "West", "Tom Okafor"),
]

# store_id, name, region_id, city, state, opened, size_sqft, traffic factor
STORES = [
    (101, "Minneapolis Uptown", 1, "Minneapolis", "MN", "2016-03-12", 32000, 1.00),
    (102, "Chicago Loop", 1, "Chicago", "IL", "2014-09-01", 45000, 1.35),
    (103, "Detroit Midtown", 1, "Detroit", "MI", "2018-05-20", 28000, 0.85),
    (104, "Milwaukee Third Ward", 1, "Milwaukee", "WI", "2019-10-04", 26000, 0.80),
    (201, "Austin Downtown", 2, "Austin", "TX", "2015-06-30", 38000, 1.15),
    (202, "Houston Heights", 2, "Houston", "TX", "2017-02-14", 40000, 1.20),
    (203, "Atlanta Midtown", 2, "Atlanta", "GA", "2016-11-11", 36000, 1.10),
    (204, "Austin Lakeline", 2, "Austin", "TX", "2025-06-15", 34000, 1.05),
    (301, "Boston Back Bay", 3, "Boston", "MA", "2013-04-02", 30000, 1.10),
    (302, "New York Chelsea", 3, "New York", "NY", "2012-08-18", 48000, 1.50),
    (303, "Philadelphia Center City", 3, "Philadelphia", "PA", "2017-07-07", 33000, 1.00),
    (304, "Baltimore Harbor", 3, "Baltimore", "MD", "2020-01-25", 25000, 0.75),
    (401, "Reno Midtown", 4, "Reno", "NV", "2018-03-03", 27000, 0.80),
    (402, "Sacramento Midtown", 4, "Sacramento", "CA", "2016-09-09", 35000, 1.05),
    (403, "Portland Pearl", 4, "Portland", "OR", "2015-05-15", 33000, 1.00),
    (404, "Seattle Capitol Hill", 4, "Seattle", "WA", "2014-10-10", 39000, 1.25),
]

# product_id, name, category, price, cost, supplier, base daily units per store
PRODUCTS = [
    (1001, "Aurora 55in 4K TV", "Electronics", 549.0, 410.0, "Lumen Displays", 0.6),
    (1002, "Pulse Wireless Earbuds", "Electronics", 89.0, 41.0, "Soundcraft Audio", 3.0),
    (1003, "Nimbus Laptop 14", "Electronics", 899.0, 690.0, "Nimbus Computing", 0.5),
    (1004, "Volt Smartwatch", "Electronics", 199.0, 120.0, "Volt Wearables", 1.2),
    (1005, "Echo Bluetooth Speaker", "Electronics", 59.0, 28.0, "Soundcraft Audio", 2.0),
    (1006, "Swift USB-C Charger", "Electronics", 25.0, 9.0, "Volt Wearables", 4.5),
    (2001, "Cotton Bath Towel Set", "Home", 39.0, 17.0, "Hearth & Loom", 2.5),
    (2002, "Ceramic Cookware Set", "Home", 129.0, 70.0, "Kitchen Forge", 0.8),
    (2003, "Memory Foam Pillow", "Home", 45.0, 19.0, "DreamWell", 2.0),
    (2004, "LED Desk Lamp", "Home", 35.0, 15.0, "Brightline", 1.8),
    (2005, "Robot Vacuum R2", "Home", 249.0, 160.0, "CleanBot", 0.4),
    (2006, "Glass Storage Containers", "Home", 29.0, 12.0, "Kitchen Forge", 2.2),
    (3001, "Organic Coffee Beans 1kg", "Grocery", 18.0, 9.5, "Highland Roasters", 8.0),
    (3002, "Sparkling Water 12-pack", "Grocery", 7.5, 3.2, "Clearwave", 12.0),
    (3003, "Granola Bars Box", "Grocery", 6.0, 2.6, "Trailmix Co", 10.0),
    (3004, "Olive Oil 1L", "Grocery", 14.0, 7.8, "Mediterra", 5.0),
    (3005, "Pasta Family Pack", "Grocery", 5.0, 2.1, "Mediterra", 9.0),
    (3006, "Dark Chocolate Bar", "Grocery", 3.5, 1.4, "Cacao Collective", 14.0),
    (4001, "Loomcraft Slim Jeans", "Apparel", 69.0, 28.0, "Loomcraft", 2.4),
    (4002, "Loomcraft Relaxed Jeans", "Apparel", 69.0, 28.0, "Loomcraft", 2.0),
    (4003, "Everyday Cotton Tee", "Apparel", 19.0, 6.0, "Basics Mill", 6.0),
    (4004, "Waterproof Rain Jacket", "Apparel", 119.0, 52.0, "Northpeak Outdoor", 0.9),
    (4005, "Merino Wool Sweater", "Apparel", 89.0, 38.0, "Northpeak Outdoor", 1.0),
    (4006, "Running Socks 3-pack", "Apparel", 15.0, 5.0, "Basics Mill", 5.0),
    (5001, "Yoga Mat Pro", "Sports", 49.0, 21.0, "FlexFit", 1.6),
    (5002, "Adjustable Dumbbells", "Sports", 299.0, 185.0, "IronCore", 0.3),
    (5003, "Trail Running Shoes", "Sports", 129.0, 62.0, "Northpeak Outdoor", 1.1),
    (5004, "Insulated Water Bottle", "Sports", 29.0, 10.0, "HydroPeak", 3.5),
    (5005, "Camping Tent 4P", "Sports", 189.0, 105.0, "Northpeak Outdoor", 0.3),
    (5006, "Resistance Bands Set", "Sports", 24.0, 8.0, "FlexFit", 2.0),
]

MONTH_FACTOR = {1: 0.85, 2: 0.85, 3: 0.95, 4: 1.0, 5: 1.0, 6: 1.02,
                7: 1.05, 8: 1.05, 9: 0.97, 10: 1.0, 11: 1.15, 12: 1.35}
CATEGORY_MONTH = {
    "Apparel": {3: 1.1, 4: 1.1, 9: 1.15, 10: 1.2, 11: 1.15, 12: 1.2},
    "Sports": {1: 1.25, 5: 1.15, 6: 1.25, 7: 1.25, 8: 1.1, 12: 0.85},
    "Grocery": {},
    "Home": {12: 1.1},
    "Electronics": {12: 1.2},
}

PROMOTIONS = [
    (1, "Spring Home Refresh", "Home", "2025-04-05", "2025-04-15", 0.10),
    (2, "Back to School", "Electronics", "2025-08-01", "2025-08-20", 0.15),
    (3, "Back to School", "Apparel", "2025-08-01", "2025-08-20", 0.15),
    (4, "Holiday Tech Days", "Electronics", "2025-11-20", "2025-12-02", 0.25),
]
PROMO_LIFT = {"Spring Home Refresh": 1.2, "Back to School": 1.3, "Holiday Tech Days": 2.6}


def _in(d: pd.Series, start: str, end: str) -> pd.Series:
    return (d >= pd.Timestamp(start)) & (d <= pd.Timestamp(end))


def generate_tables(seed: int = SEED) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)

    regions = pd.DataFrame(REGIONS, columns=["region_id", "region_name", "regional_manager"])
    stores = pd.DataFrame(
        [s[:7] for s in STORES],
        columns=["store_id", "store_name", "region_id", "city", "state", "opened_date", "size_sqft"],
    )
    products = pd.DataFrame(
        [p[:6] for p in PRODUCTS],
        columns=["product_id", "product_name", "category", "list_price", "unit_cost", "supplier"],
    )
    promotions = pd.DataFrame(
        PROMOTIONS, columns=["promo_id", "promo_name", "category", "start_date", "end_date", "discount_pct"]
    )

    # Full grid: every day x store x product.
    days = pd.date_range(START, END, freq="D")
    grid = pd.MultiIndex.from_product(
        [days, [s[0] for s in STORES], [p[0] for p in PRODUCTS]], names=["sale_date", "store_id", "product_id"]
    ).to_frame(index=False)

    store_traffic = {s[0]: s[7] for s in STORES}
    store_region = {s[0]: s[2] for s in STORES}
    store_open = {s[0]: pd.Timestamp(s[5]) for s in STORES}
    prod = {p[0]: p for p in PRODUCTS}

    d = grid["sale_date"]
    cat = grid["product_id"].map(lambda p: prod[p][2])
    region = grid["store_id"].map(store_region)
    base = grid["product_id"].map(lambda p: prod[p][6]).astype(float)
    price = grid["product_id"].map(lambda p: prod[p][3]).astype(float)

    month = d.dt.month
    lam = base * grid["store_id"].map(store_traffic) * month.map(MONTH_FACTOR)
    cat_month = np.array([CATEGORY_MONTH[c].get(m, 1.0) for c, m in zip(cat, month)])
    lam *= cat_month
    lam *= np.where(d.dt.dayofweek >= 5, 1.25, 1.0)
    lam *= 1 + 0.06 * (d.dt.dayofyear / 365)  # gentle growth through the year

    discount = np.zeros(len(grid))

    # Promotions
    for _, name, category, start, end, pct in PROMOTIONS:
        mask = (cat == category) & _in(d, start, end)
        lam[mask] *= PROMO_LIFT[name]
        discount[mask.to_numpy()] = pct

    # Home price-match program from Oct 1: -10% price, +15% units
    pm = (cat == "Home") & (d >= pd.Timestamp("2025-10-01"))
    lam[pm] *= 1.15
    discount[pm.to_numpy()] = np.maximum(discount[pm.to_numpy()], 0.10)

    # East winter storm, Feb 10-12
    storm = (region == 3) & _in(d, "2025-02-10", "2025-02-12")
    lam[storm] *= 0.08

    # Reno distribution center outage, Aug 4-29: West stores
    outage = (region == 4) & _in(d, "2025-08-04", "2025-08-29")
    lam[outage] *= np.where(cat[outage] == "Grocery", 0.6, 0.4)

    # Austin Lakeline opens Jun 15, with a grand-opening bump in its first two weeks
    opened = d >= grid["store_id"].map(store_open)
    lam[~opened] = 0
    bump = (grid["store_id"] == 204) & _in(d, "2025-06-15", "2025-06-29")
    lam[bump] *= 1.5

    units = rng.poisson(lam.to_numpy())
    grid["units_sold"] = units
    grid["unit_price"] = price.round(2)
    grid["discount_pct"] = discount
    grid["revenue"] = (units * price * (1 - discount)).round(2)
    sales = grid[grid["units_sold"] > 0].copy()

    # Returns
    rate = np.where(sales["product_id"].isin([4001, 4002]).to_numpy()
                    & _in(sales["sale_date"], "2025-03-24", "2025-05-10").to_numpy(), 0.28, 0.035)
    rate = np.where(sales["product_id"].map(lambda p: prod[p][2]).eq("Electronics"), rate + 0.01, rate)
    returned = rng.binomial(sales["units_sold"].to_numpy(), rate)
    rets = sales.loc[returned > 0, ["sale_date", "store_id", "product_id"]].copy()
    rets["units_returned"] = returned[returned > 0]
    defect = rets["product_id"].isin([4001, 4002]) & _in(rets["sale_date"], "2025-03-24", "2025-05-10")
    normal_reasons = np.array(["Changed mind", "Damaged in transit", "Defective", "Size/fit issue", "Not as described"])
    reasons = rng.choice(normal_reasons, size=len(rets), p=[0.40, 0.15, 0.20, 0.15, 0.10])
    defect_reasons = rng.choice(np.array(["Size/fit issue", "Changed mind"]), size=len(rets), p=[0.85, 0.15])
    rets["reason"] = np.where(defect, defect_reasons, reasons)
    # Returns are processed 1-14 days after purchase
    rets["return_date"] = rets["sale_date"] + pd.to_timedelta(rng.integers(1, 15, size=len(rets)), unit="D")
    rets = rets[rets["return_date"] <= pd.Timestamp(END)]
    rets = rets.rename(columns={"sale_date": "purchase_date"}).reset_index(drop=True)
    rets.insert(0, "return_id", np.arange(1, len(rets) + 1))
    rets = rets[["return_id", "return_date", "purchase_date", "store_id", "product_id", "units_returned", "reason"]]

    sales = sales.reset_index(drop=True)
    sales.insert(0, "sale_id", np.arange(1, len(sales) + 1))

    for df, cols in ((sales, ["sale_date"]), (rets, ["return_date", "purchase_date"])):
        for c in cols:
            df[c] = df[c].dt.strftime("%Y-%m-%d")

    return {
        "regions": regions,
        "stores": stores,
        "products": products,
        "promotions": promotions,
        "sales": sales,
        "returns": rets,
    }


def write_demo_pack(out_dir: Path, seed: int = SEED) -> Path:
    """Write tables as CSV plus the business documents into out_dir."""
    tables_dir = out_dir / "tables"
    docs_dir = out_dir / "docs"
    tables_dir.mkdir(parents=True, exist_ok=True)
    docs_dir.mkdir(parents=True, exist_ok=True)
    for name, df in generate_tables(seed).items():
        df.to_csv(tables_dir / f"{name}.csv", index=False)
    for doc in sorted(DOCS_DIR.glob("*.md")):
        (docs_dir / doc.name).write_text(doc.read_text(encoding="utf-8"), encoding="utf-8")
    return out_dir
