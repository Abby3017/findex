from src.retrieval.auto_expansion import AliasMatcher, extract_pairs, mine_abbreviations

TABLE = {"AAPL": ["Apple Inc.", "Apple"], "GOOGL": ["Alphabet Inc.", "Google"], "V": ["Visa Inc."], "DAL": ["Delta Air Lines"]}


def test_extract_pairs_basic():
    t = "We follow generally accepted accounting principles (GAAP) and the Federal Trade Commission (FTC) rules."
    assert ("GAAP", "generally accepted accounting principles") in extract_pairs(t)
    assert ("FTC", "Federal Trade Commission") in extract_pairs(t)


def test_extract_pairs_rejects_non_abbreviation():
    assert extract_pairs("we sold units (see Note 5) and revenue (ABC)") == []


def test_mine_min_count():
    txt = "capital expenditures (CapEx) rose"
    assert "capex" not in mine_abbreviations([txt], min_count=2)
    assert mine_abbreviations([txt, txt], min_count=2)["capex"]["count"] == 2


def test_alias_match_exact_typo_alt_name_short_ticker():
    m = AliasMatcher(TABLE)
    assert m.match("APPL new product") == ["AAPL"]  # typo -> fuzzy
    assert m.match("Google capex") == ["GOOGL"]  # alt name
    assert m.match("how is V doing") == ["V"]
    assert m.match("what is v about") == []  # lowercase single letter ignored
    assert m.terms("AAPL") == ["AAPL", "Apple"]  # legal suffix stripped, deduped
