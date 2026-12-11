import pytest

from app.tools.financial import (
    calculate_variance,
    candidates_from_table,
    detect_unit,
    extract_numbers,
    extract_row_values,
    metric_aliases,
    normalize_metric,
    numbers_match,
    parse_cell_number,
    parse_number,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("41,635", 41635),
        ("41 635", 41635),
        ("41\u00a0635", 41635),
        ("1,234.5", 1234.5),
        ("1.234,5", 1234.5),
        ("€ 41,635", 41635),
        ("(1,200)", -1200),
        ("-3.5%", -3.5),
        ("12.5%", 12.5),
        ("n.a.", None),
        ("—", None),
        ("", None),
        ("1.2bn", 1.2),
    ],
)
def test_parse_number(raw, expected):
    assert parse_number(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("41,081 100.0%", 41081),
        ("37,817 100.0%", 37817),
        ("(13,205) -32.1%", -13205),
        ("€ 41,635", 41635),
        ("5,560 13.5%", 5560),
        ("n.a.", None),
    ],
)
def test_parse_cell_number_keeps_value_and_drops_percentage(raw, expected):
    assert parse_cell_number(raw) == expected


def test_extract_numbers_ignores_currency_and_keeps_year():
    values = extract_numbers("In FY2022 revenue was €41,635 million, up 8.1%.")
    assert 2022 in values
    assert 41635 in values
    assert 8.1 in values


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Revenue 48,200 45,000 41,635", [48200, 45000, 41635]),
        ("41 635", [41635]),
        ("41\u00a0635", [41635]),
        ("Employees 12 345", [12345]),
        ("Net sales 1 234 567", [1234567]),
        ("Revenue 48,200 100.0% margin", [48200, 100.0]),
    ],
)
def test_extract_numbers_does_not_merge_separate_values(text, expected):
    assert extract_numbers(text) == expected


def test_numbers_match_tolerance():
    assert numbers_match(41635, 41635.0)
    assert numbers_match(41635, 41600, tolerance=0.01)
    assert not numbers_match(41635, 45000, tolerance=0.01)
    assert not numbers_match(0, 0.1)


@pytest.mark.parametrize(
    ("previous", "current", "absolute", "percentage", "direction"),
    [
        (100, 110, 10, 10.0, "increase"),
        (100, 90, -10, -10.0, "decrease"),
        (100, 100, 0, 0.0, "unchanged"),
        (0, 10, 10, None, "increase"),
    ],
)
def test_calculate_variance(previous, current, absolute, percentage, direction):
    result = calculate_variance(previous, current)
    assert result.absolute_change == absolute
    assert result.percentage_change == percentage
    assert result.direction == direction


def test_metric_normalization_and_aliases():
    assert normalize_metric("Total revenue") == "revenue"
    assert normalize_metric("Scope 1 and 2 emissions") == "scope1_2_emissions"
    assert normalize_metric("Gross Scope 1 emissions") == "scope1_emissions"
    canonical, aliases = metric_aliases("net profit")
    assert canonical == "net_income"
    assert "net profit" in aliases


def test_candidates_from_table_maps_year_columns():
    columns = ["EUR million", "2024", "2023", "2022"]
    rows = [
        ["Revenue", "48,200", "45,000", "41,635"],
        ["Net income", "4,200", "3,900", "3,500"],
    ]
    candidates = candidates_from_table(
        columns,
        rows,
        aliases=["revenue", "net sales"],
        periods=[2022, 2023, 2024],
        caption="Consolidated key figures (in millions of euros)",
    )
    revenue = [c for c in candidates if c.row_label == "Revenue"]
    assert {c.period for c in revenue} == {2022, 2023, 2024}
    assert {c.period: c.value for c in revenue}[2022] == 41635.0
    assert all(c.unit == "million" for c in revenue)


def test_candidates_from_table_handles_transposed_layout():
    """Year headers with the metric in the first column must not shift periods."""
    columns = ["2024", "2023", "2022"]
    rows = [["Revenue", "48,200", "45,000", "41,635"]]
    candidates = candidates_from_table(
        columns,
        rows,
        aliases=["revenue", "net sales"],
        periods=[2022, 2023, 2024],
        caption="Consolidated key figures (in millions of euros)",
    )
    assert {(c.period, c.value) for c in candidates} == {
        (2024, 48200.0),
        (2023, 45000.0),
        (2022, 41635.0),
    }


def test_transposed_layout_with_missing_values_is_not_guessed():
    """Fewer values than year headers must be skipped, not shifted."""
    columns = ["2024", "2023", "2022"]
    rows = [["Revenue", "48,200", "45,000"]]
    candidates = candidates_from_table(
        columns,
        rows,
        aliases=["revenue", "net sales"],
        periods=[2022, 2023, 2024],
        caption="Consolidated key figures (in millions of euros)",
    )
    assert candidates == []


def test_merged_row_values_do_not_partially_match_percentages():
    """A percent sign must discard its number whole, never a prefix of it."""
    assert extract_row_values("Revenue 20% 50%") == []
    assert extract_row_values("3 . 8 %") == []
    assert extract_row_values("43,070 42,997 +0.2 %") == [43070.0, 42997.0]


def test_merged_row_values_are_mapped_to_year_columns():
    columns = ["", "2023", "", "", ""]
    rows = [["Total net sales 43,070 42,997 +0.2 % +5.3 %", "", "", "", ""]]
    candidates = candidates_from_table(
        columns,
        rows,
        aliases=["net sales", "revenue"],
        periods=[2023, 2024],
        caption="Consolidated net sales (€ million)",
    )
    assert [(c.period, c.value) for c in candidates] == [(2023, 43070.0)]

    scope_columns = ["", "2024", "2023"]
    scope_rows = [["TOTAL SCOPE 1 & 2 (market-based) (tCO2e) 450,361 423,222", "", ""]]
    scope = candidates_from_table(
        scope_columns,
        scope_rows,
        aliases=["scope 1 and 2"],
        periods=[2023, 2024],
        caption="Scope 1 and 2 emissions",
    )
    assert {(c.period, c.value) for c in scope} == {(2024, 450361.0), (2023, 423222.0)}


def test_detect_unit():
    assert detect_unit("€ 41,635 million") == ("million", "EUR")
    assert detect_unit("48,200 (in billions)") == ("billion", None)
    assert detect_unit("12.5%") == ("percent", None)
