import pytest


@pytest.mark.parametrize("query,expected", [
    ("Why did West region sales drop in August? Reno warehouse", "02_incident_report_reno_dc_outage.md"),
    ("Loomcraft jeans sizing returns", "05_quality_memo_loomcraft_denim.md"),
    ("When did Austin Lakeline open", "06_store_opening_austin_lakeline.md"),
    ("ValueNest competitor price match Home", "07_meeting_notes_q4_pricing.md"),
    ("winter storm East stores closed February", "08_ops_note_east_winter_storm.md"),
    ("which column holds units_sold in sales table", "data_dictionary.md"),
])
def test_hybrid_retrieval_finds_the_right_document(analyst_factory, query, expected):
    docs = analyst_factory().retriever.invoke(query)
    assert expected in [d.metadata["source"] for d in docs]


def test_profiles_cover_all_tables(analyst_factory):
    kb = analyst_factory().kb
    assert {p["table"] for p in kb.profiles()} == {"products", "promotions", "regions", "returns", "sales", "stores"}
    sales = next(p for p in kb.profiles() if p["table"] == "sales")
    date_col = next(c for c in sales["columns"] if c["name"] == "sale_date")
    assert date_col["dtype"] == "date" and date_col["min"] == "2025-01-01"
