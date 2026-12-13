"""Unit-normalization hardening.

* M2: units must be validated and canonicalized before two figures are
  compared, so ``%`` is never weighed against an absolute amount, thousand /
  million / billion share one base, and emissions scales (t / kt / MtCO2e)
  are commensurate.
* M3: narrow no-break space (U+202F) and thin space (U+2009) group thousands
  in modern annual reports and must parse like an ordinary space.
* Cleanup: ``_canonical_candidate`` always returns a value and the restatement
  hint uses a reachable, meaningful threshold.
"""

from uuid import UUID

import pytest

from app.agents.nodes import (
    _canonical_candidate,
    _comparable_pair,
    _detect_numeric_contradictions,
    _text_contains_value,
)
from app.db.models import DocumentType
from app.schemas.research import Contradiction, FactCandidate, PeriodValue
from app.tools.financial import (
    CanonicalValue,
    are_comparable,
    calculate_variance,
    canonicalize_value,
    detect_unit,
    extract_numbers,
    normalize_unit,
    parse_number,
)

# ---------------------------------------------------------------------------
# Unit aliases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("%", "percent"),
        ("pct", "percent"),
        ("percentage", "percent"),
        ("percent", "percent"),
        ("m", "million"),
        ("mn", "million"),
        ("million", "million"),
        ("millions", "million"),
        ("bn", "billion"),
        ("billion", "billion"),
        ("billions", "billion"),
        ("k", "thousand"),
        ("thousand", "thousand"),
        ("thousands", "thousand"),
        ("tco2e", "tCO2e"),
        ("tco2", "tCO2e"),
        ("ktco2e", "ktCO2e"),
        ("kt", "ktCO2e"),
        ("mtco2e", "MtCO2e"),
        (" MtCO2e ", "MtCO2e"),
    ],
)
def test_normalize_unit_aliases(raw, expected):
    assert normalize_unit(raw) == expected


@pytest.mark.parametrize("raw", [None, "", "   ", "n.a."])
def test_normalize_unit_keeps_absent_units_absent(raw):
    assert normalize_unit(raw) is None


def test_normalize_unit_passes_unknown_units_through():
    assert normalize_unit("litres") == "litres"


def test_fact_candidate_normalizes_its_unit_on_construction():
    base = dict(
        period=2024,
        value=41.6,
        document_id=UUID("00000000-0000-0000-0000-000000000001"),
        document_title="Annual report",
        page_number=10,
        quote="Net sales 41.6bn",
    )
    assert FactCandidate(**base, unit="bn").unit == "billion"
    assert FactCandidate(**base, unit="%").unit == "percent"
    assert FactCandidate(**base, unit="tco2").unit == "tCO2e"
    assert FactCandidate(**base, unit="mtco2e").unit == "MtCO2e"
    assert FactCandidate(**base, unit=None).unit is None


# ---------------------------------------------------------------------------
# Common-base canonicalization
# ---------------------------------------------------------------------------


def test_currency_metrics_are_canonicalized_to_millions():
    raw = canonicalize_value(41635, None, "EUR", "revenue")
    million = canonicalize_value(41635, "million", "EUR", "revenue")
    billion = canonicalize_value(41.6, "bn", "EUR", "revenue")
    thousand = canonicalize_value(1000, "thousand", "EUR", "revenue")

    assert raw.dimension == million.dimension == "money"
    assert raw.unit == "million"
    assert raw.value == pytest.approx(41635)
    assert million.value == pytest.approx(41635)
    assert billion.value == pytest.approx(41600)
    assert thousand.value == pytest.approx(1)


def test_emissions_are_canonicalized_to_tonnes():
    tonnes = canonicalize_value(450361, "tCO2e", None, "scope1_2_emissions")
    kilotonnes = canonicalize_value(450.4, "ktCO2e", None, "scope1_2_emissions")
    megatonnes = canonicalize_value(0.45, "MtCO2e", None, "scope1_2_emissions")
    unitless = canonicalize_value(450361, None, None, "scope1_2_emissions")

    assert tonnes.dimension == kilotonnes.dimension == "emissions"
    assert tonnes.unit == "tCO2e"
    assert tonnes.value == pytest.approx(450361)
    assert kilotonnes.value == pytest.approx(450400)
    assert megatonnes.value == pytest.approx(450000)
    # A raw emissions figure is tonnes by default.
    assert unitless.value == pytest.approx(450361)


def test_employee_counts_default_to_a_raw_count():
    raw = canonicalize_value(41635, None, None, "employees")
    thousand = canonicalize_value(41.6, "thousand", None, "employees")

    assert raw.dimension == "count"
    assert raw.value == pytest.approx(41635)
    assert thousand.value == pytest.approx(41600)
    assert raw.unit is None


def test_percent_is_its_own_dimension():
    share = canonicalize_value(12, "%", None, "revenue")
    assert share.dimension == "percent"
    assert share.value == pytest.approx(12)


def test_percent_and_absolute_are_incompatible():
    share = canonicalize_value(12, "percent", None, "revenue")
    absolute = canonicalize_value(12, None, None, "revenue")
    assert not are_comparable(share, absolute)


def test_differing_currencies_are_incompatible():
    eur = canonicalize_value(1, "million", "EUR", "revenue")
    usd = canonicalize_value(1, "million", "USD", "revenue")
    assert not are_comparable(eur, usd)
    assert are_comparable(eur, canonicalize_value(1, "billion", "EUR", "revenue"))


def test_unknown_units_are_only_comparable_with_themselves():
    litres = canonicalize_value(10, "litres", None, "energy_consumption")
    million = canonicalize_value(10, "million", None, "energy_consumption")
    more_litres = canonicalize_value(12, "litres", None, "energy_consumption")
    assert litres.dimension == "unit:litres"
    assert not are_comparable(litres, million)
    assert are_comparable(litres, more_litres)


# ---------------------------------------------------------------------------
# Contradiction comparison
# ---------------------------------------------------------------------------


def _candidate(value: float, unit: str | None, *, doc: int = 1, **overrides) -> FactCandidate:
    base = dict(
        period=2022,
        value=value,
        unit=unit,
        currency="EUR",
        document_id=UUID(f"00000000-0000-0000-0000-00000000000{doc}"),
        document_title=f"Reporting document {doc}",
        document_doc_type=DocumentType.ANNUAL_REPORT,
        document_fiscal_year=2022,
        row_label="Revenue",
        page_number=10,
        quote="",
        source_kind="text",
        verified=True,
    )
    base.update(overrides)
    return FactCandidate(**base)  # type: ignore[arg-type]


def _contradictions(metric: str, *candidates: FactCandidate) -> list[Contradiction]:
    return _detect_numeric_contradictions({metric: list(candidates)})


def test_percent_sign_against_an_absolute_amount_is_not_a_contradiction():
    share = _candidate(12.0, "%")
    absolute = _candidate(20.0, None, doc=2, currency=None)
    assert _contradictions("revenue", share, absolute) == []


def test_tonnes_and_kilotonnes_are_commensurate():
    tonnes = _candidate(450361, "tCO2e", currency=None, row_label="Scope 1 and 2")
    kilotonnes = _candidate(
        450.4, "ktCO2e", doc=2, currency=None, row_label="Scope 1 and 2"
    )
    assert _contradictions("scope1_2_emissions", tonnes, kilotonnes) == []


def test_million_synonyms_contradict_when_the_amounts_differ():
    a = _candidate(43070, "m")
    b = _candidate(37817, "m", doc=2)
    contradictions = _contradictions("revenue", a, b)
    assert len(contradictions) == 1
    assert contradictions[0].relative_difference == pytest.approx(0.1219, abs=0.001)


def test_raw_value_against_billions_is_not_a_contradiction():
    raw = _candidate(41635, None)
    billions = _candidate(41.6, "bn", doc=2)
    assert _contradictions("revenue", raw, billions) == []


def test_raw_value_against_millions_is_a_contradiction():
    raw = _candidate(1000, None)
    million = _candidate(1, "m", doc=2)
    assert len(_contradictions("revenue", raw, million)) == 1


def test_restatement_hint_is_used_for_a_large_gap():
    a = _candidate(43070, "million")
    b = _candidate(37817, "million", doc=2)
    description = _contradictions("revenue", a, b)[0].description
    assert "restatement" in description.lower()


def test_restatement_hint_is_not_used_for_a_rounding_gap():
    a = _candidate(41635, "million")
    b = _candidate(41000, "million", doc=2)
    contradictions = _contradictions("revenue", a, b)
    assert len(contradictions) == 1
    assert "restatement" not in contradictions[0].description.lower()


# ---------------------------------------------------------------------------
# Period variance uses the same canonicalization
# ---------------------------------------------------------------------------


def test_revenue_variance_between_raw_and_billions_is_below_a_tenth_of_a_percent():
    previous = PeriodValue(period=2023, value=41635.0, unit=None, currency="EUR")
    current = PeriodValue(period=2024, value=41.6, unit="bn", currency="EUR")

    pair = _comparable_pair(previous, current, metric="revenue")

    assert pair is not None
    prev_value, cur_value, unit = pair
    assert unit == "million"
    variance = calculate_variance(prev_value, cur_value)
    assert variance.percentage_change == pytest.approx(-0.084, abs=0.005)


def test_variance_works_across_emissions_scales():
    previous = PeriodValue(period=2023, value=450361.0, unit="tCO2e")
    current = PeriodValue(period=2024, value=450.4, unit="ktCO2e")

    pair = _comparable_pair(previous, current, metric="scope1_2_emissions")

    assert pair is not None
    prev_value, cur_value, unit = pair
    assert unit == "tCO2e"
    # 450,361 t vs 450,400 t: a 39 t gap, rounded to two decimals by design.
    assert prev_value == pytest.approx(450361)
    assert cur_value == pytest.approx(450400)
    assert calculate_variance(prev_value, cur_value).percentage_change == pytest.approx(0.01)


def test_variance_uses_count_scale_for_employees():
    previous = PeriodValue(period=2023, value=41200.0, unit=None)
    current = PeriodValue(period=2024, value=41.5, unit="thousand")

    pair = _comparable_pair(previous, current, metric="employees")

    assert pair is not None
    assert pair[0] == pytest.approx(41200)
    assert pair[1] == pytest.approx(41500)


def test_variance_still_rejects_percent_against_an_absolute_amount():
    previous = PeriodValue(period=2023, value=41635.0, unit=None)
    current = PeriodValue(period=2024, value=12.5, unit="%")
    assert _comparable_pair(previous, current, metric="revenue") is None


# ---------------------------------------------------------------------------
# Cleanup: _canonical_candidate never returns None
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "unit", "metric"),
    [
        (41635, None, "revenue"),
        (41.6, "bn", "revenue"),
        (450.4, "ktCO2e", "scope1_2_emissions"),
        (12, "%", "gender_diversity"),
        (10, "litres", "energy_consumption"),
        (41635, None, None),
    ],
)
def test_canonical_candidate_always_returns_a_value(value, unit, metric):
    candidate = _candidate(value, unit)
    canonical = _canonical_candidate(candidate, metric)
    assert isinstance(canonical, CanonicalValue)
    assert isinstance(canonical.value, float)


def test_canonical_candidate_dimension_matches_the_metric():
    assert _canonical_candidate(_candidate(41635, None), "revenue").dimension == "money"
    assert (
        _canonical_candidate(_candidate(450361, "tco2"), "scope1_2_emissions").dimension
        == "emissions"
    )


# ---------------------------------------------------------------------------
# M3: narrow no-break and thin spaces
# ---------------------------------------------------------------------------


def test_parse_number_accepts_narrow_no_break_space():
    assert parse_number("41\u202f081") == 41081


def test_parse_number_accepts_thin_space():
    assert parse_number("41\u2009081") == 41081


def test_parse_number_keeps_decimals_after_narrow_no_break_space():
    assert parse_number("41 081,5") == pytest.approx(41081.5)
    assert parse_number("41\u202f081,5") == pytest.approx(41081.5)


@pytest.mark.parametrize("separator", ["\u202f", "\u2009"])
def test_extract_numbers_reads_narrow_spaces_as_grouping(separator):
    assert extract_numbers(f"Net sales 41{separator}081") == [41081]


def test_exact_gate_accepts_a_narrow_space_value_and_rejects_a_near_value():
    assert _text_contains_value("| Net sales | 41\u202f081 |", 41081)
    assert not _text_contains_value("Net sales 41,100 million euros", 41081)


def test_detect_unit_recognizes_kilo_and_megatonnes():
    assert detect_unit("| ktCO2e |")[0] == "ktCO2e"
    assert detect_unit("MtCO2e")[0] == "MtCO2e"
    assert detect_unit("tCO2e")[0] == "tCO2e"
