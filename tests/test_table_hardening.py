"""Table extraction/selection hardening regressions.

Every case is taken from the real Sanofi corpus or reproduces a defect observed
while running the evaluation suite:

* Sanofi 20-F FY2022 page 281 has a merged segment header row and a single
  ``Net sales`` cell holding every business unit plus the group total
  (``30,688 7,229 5,080 — 42,997``). Reading the first number as consolidated
  revenue produced a false ``30,688 vs 37,651`` contradiction.
* Sanofi FY2022-FY2023 as-reported net sales (42,997 / 43,070) include Opella,
  FY2024 (41,081) excludes it. The series must carry a perimeter warning.
* A regional question must keep its segment table instead of losing it because
  the question never says the word "segment".
* The flattened ``employees = 420`` liability row is already covered by
  ``tests/test_recall_employees.py``; it must stay impossible to re-introduce.
"""

from types import SimpleNamespace
from uuid import UUID

from app.db.models import DocumentType
from app.schemas.research import FactCandidate
from app.tools.financial import candidates_from_table

DOC_2022 = UUID("00000000-0000-0000-0000-000000000022")
DOC_2023 = UUID("00000000-0000-0000-0000-000000000023")
DOC_2024 = UUID("00000000-0000-0000-0000-000000000024")

# Real shape of Sanofi FY2022 20-F page 281: the business-unit labels are the
# header row and every unit column was merged into the single "Net sales" cell.
SEGMENT_COLUMNS = ["(\u20ac million)", "2022"]
SEGMENT_ROWS = [
    ["", "Consumer Total Pharmaceuticals Vaccines Healthcare Other(a) Sanofi"],
    ["Net sales", "30,688 7,229 5,080 \u2014 42,997"],
    [
        "Business operating income 11,043 3,168 1,810 (2,981) 13,040",
        "",
    ],
]


# ---------------------------------------------------------------------------
# 1. Merged segment cells must never become a consolidated value
# ---------------------------------------------------------------------------


def test_merged_segment_row_never_yields_a_consolidated_value():
    found = candidates_from_table(
        SEGMENT_COLUMNS,
        SEGMENT_ROWS,
        aliases=["revenue", "net sales", "sales"],
        periods=[2022],
    )
    values = {round(candidate.value) for candidate in found}
    assert 30688 not in values
    assert 7229 not in values
    assert 5080 not in values
    # Anything this table still yields is a slice, never the group figure.
    assert all(candidate.scope == "segment" for candidate in found)


def test_segment_header_row_tags_an_otherwise_single_valued_row():
    found = candidates_from_table(
        ["(\u20ac million)", "2022"],
        [
            ["", "Pharmaceuticals Vaccines Consumer Healthcare Other Sanofi"],
            ["Net sales", "30,688"],
        ],
        aliases=["revenue", "net sales", "sales"],
        periods=[2022],
    )
    assert found
    assert all(candidate.scope == "segment" for candidate in found)


def test_region_label_on_the_row_tags_the_candidate():
    found = candidates_from_table(
        ["(\u20ac million)", "2023"],
        [
            ["Net sales - Europe", "10,392"],
            ["Net sales - United States", "18,984"],
        ],
        aliases=["revenue", "net sales", "sales"],
        periods=[2023],
    )
    assert {round(candidate.value) for candidate in found} == {10392, 18984}
    assert all(candidate.scope == "segment" for candidate in found)


def test_consolidated_key_figures_table_is_not_tagged_as_segment():
    found = candidates_from_table(
        ["(\u20ac million)", "2024", "2023"],
        [
            ["Net sales", "41,081", "37,817"],
            ["Operating income", "10,656", "8,126"],
        ],
        aliases=["revenue", "net sales", "sales"],
        periods=[2024, 2023],
    )
    assert found
    assert all(candidate.scope is None for candidate in found)


def test_regional_question_keeps_the_only_segment_table():
    from app.agents.nodes import _select_series

    candidate = FactCandidate(
        period=2023,
        value=18984,
        unit="million",
        currency="EUR",
        document_id=DOC_2023,
        document_title="Sanofi 20-F 2023",
        document_doc_type=DocumentType.ANNUAL_REPORT,
        document_fiscal_year=2023,
        row_label="Net sales - United States",
        page_number=283,
        quote="Net sales - United States | 2023 | 18,984",
        source_kind="table",
        confidence=0.9,
        scope="segment",
        verified=True,
    )
    question = "What were Sanofi's net sales in the United States in FY2023?"
    assert _select_series(
        [candidate], [2023], question, "revenue", allow_segments=True
    ) == {2023: candidate}
    # A group question must still ignore the slice.
    assert (
        _select_series([candidate], [2023], "What were Sanofi's net sales in FY2023?", "revenue")
        == {}
    )


def test_total_row_inside_a_segment_table_stays_consolidated():
    """Sanofi 20-F FY2023 p.75: a 'Total net sales' row under segment rows."""
    found = candidates_from_table(
        ["", "2023", "", ""],
        [
            ["Biopharma segment", "37,890", "37,812", "+0.2 % +5.1 %"],
            ["Consumer Healthcare segment", "5,180", "5,185", "-0.1 % +6.3 %"],
            ["Total net sales 43,070 42,997 +0.2 % +5.3 %", "", "", ""],
        ],
        aliases=["revenue", "net sales", "sales"],
        periods=[2023],
    )
    total = [candidate for candidate in found if round(candidate.value) == 43070]
    assert total
    assert all(candidate.scope is None for candidate in total)


def test_esg_row_listing_line_items_keeps_its_leading_total():
    """Sanofi 2024 Sustainability p.38: one cell, one figure per listed item."""
    found = candidates_from_table(
        ["", "2024", "2019 % 2023 2022 (baseline)"],
        [
            [
                "Total Gross indirect (Scope 3 GHG emissions - tCOe) 2 "
                "1. Purchased goods and services 2. Capital goods "
                "15. Investment",
                "3,822,627 2,656,331 181,848 27,511",
                "",
            ]
        ],
        aliases=["scope 3", "scope3 emissions"],
        periods=[2024],
    )
    assert 3822627 in {round(candidate.value) for candidate in found}


def test_ambiguous_merged_cell_outside_a_segment_table_is_skipped():
    """Sanofi 2024 Sustainability p.41: three line items in one flat cell."""
    found = candidates_from_table(
        ["Biogenic emissions (carbon only)", "2024"],
        [
            [
                "Biogenic carbon emissions \u2013 Scope 1 (tCO) 2 "
                "Biogenic carbon emissions \u2013 Scope 2 (tCO) 2 "
                "Biogenic carbon emissions in the value chain \u2013 Scope 3 (tCO) 2",
                "53,092 0 0",
            ]
        ],
        aliases=["scope 3", "scope 1"],
        periods=[2024],
    )
    assert found == []


# ---------------------------------------------------------------------------
# 2. A segment/slice candidate never pairs into a contradiction
# ---------------------------------------------------------------------------


def _table_candidate(
    value: float,
    *,
    fiscal_year: int,
    document_id: UUID,
    label: str = "Net sales",
    scope: str | None = None,
    period: int | None = None,
    unit: str = "million",
) -> FactCandidate:
    return FactCandidate(
        period=period if period is not None else min(fiscal_year, 2024),
        value=value,
        unit=unit,
        currency="EUR",
        document_id=document_id,
        document_title=f"Sanofi 20-F {fiscal_year}",
        document_doc_type=DocumentType.ANNUAL_REPORT,
        document_fiscal_year=fiscal_year,
        row_label=label,
        page_number=281,
        quote=f"{label} | table | {value:g}",
        source_kind="table",
        confidence=0.6,
        verified=True,
        scope=scope,
    )


def test_merged_segment_value_never_contradicts_the_restated_group_value():
    from app.agents.nodes import _detect_numeric_contradictions

    segment = _table_candidate(
        30688, fiscal_year=2022, document_id=DOC_2022, scope="segment"
    )
    restated = _table_candidate(37651, fiscal_year=2024, document_id=DOC_2024)
    assert _detect_numeric_contradictions({"revenue": [segment, restated]}) == []


def test_opella_slice_never_contradicts_the_group_value():
    from app.agents.nodes import _detect_numeric_contradictions

    opella = _table_candidate(
        4884, fiscal_year=2023, document_id=DOC_2023, scope="discontinued"
    )
    group = _table_candidate(43070, fiscal_year=2023, document_id=DOC_2023)
    assert _detect_numeric_contradictions({"revenue": [opella, group]}) == []


# ---------------------------------------------------------------------------
# 3. Regional questions must be treated as segment questions
# ---------------------------------------------------------------------------


def test_asks_segments_recognizes_regional_questions():
    from app.agents.nodes import asks_segments

    assert asks_segments(
        "What were Sanofi's net sales in the United States in FY2023?"
    )
    assert asks_segments("Compare Sanofi revenue in Europe and China.")
    assert asks_segments("Break down Sanofi's net sales by geography.")
    assert not asks_segments(
        "Compare Sanofi's net sales across FY2022, FY2023 and FY2024."
    )
    assert not asks_segments("Approximately how many employees did Sanofi have in FY2022?")


# ---------------------------------------------------------------------------
# 4. A mixed-perimeter series must carry an explicit warning
# ---------------------------------------------------------------------------


def _fin01_candidates() -> list[FactCandidate]:
    """As-reported series (documents FY2022-FY2024) plus 2024 comparatives."""
    return [
        _table_candidate(
            42997, fiscal_year=2022, document_id=DOC_2022, label="Revenue", period=2022
        ),
        _table_candidate(
            43070, fiscal_year=2023, document_id=DOC_2023, label="Total net sales", period=2023
        ),
        _table_candidate(37651, fiscal_year=2024, document_id=DOC_2024, period=2022),
        _table_candidate(37817, fiscal_year=2024, document_id=DOC_2024, period=2023),
        _table_candidate(41081, fiscal_year=2024, document_id=DOC_2024, period=2024),
    ]


def test_mixed_perimeter_series_warns_that_it_is_not_like_for_like():
    from app.agents.nodes import _mixed_perimeter_note, _select_series

    candidates = _fin01_candidates()
    selected = _select_series(
        candidates, [2022, 2023, 2024], "Compare Sanofi's net sales", "revenue"
    )
    assert {period: c.value for period, c in selected.items()} == {
        2022: 42997,
        2023: 43070,
        2024: 41081,
    }
    note = _mixed_perimeter_note(
        selected, candidates, [2022, 2023, 2024], "revenue", "Sanofi"
    )
    assert note is not None
    lowered = note.lower()
    assert "as-reported" in lowered
    assert "like-for-like" in lowered
    assert "opella" in lowered


def test_consistent_single_document_series_carries_no_warning():
    from app.agents.nodes import _mixed_perimeter_note

    candidates = _fin01_candidates()
    consistent = {
        candidate.period: candidate
        for candidate in candidates
        if candidate.document_id == DOC_2024 and candidate.period in {2022, 2023, 2024}
    }
    assert {period: c.value for period, c in consistent.items()} == {
        2022: 37651,
        2023: 37817,
        2024: 41081,
    }
    assert _mixed_perimeter_note(consistent, candidates, [2022, 2023, 2024]) is None


def test_perimeter_warning_reaches_the_answer_gaps():
    from app.agents.nodes import _mixed_perimeter_note, _select_series

    candidates = _fin01_candidates()
    selected = _select_series(
        candidates, [2022, 2023, 2024], "Compare Sanofi's net sales", "revenue"
    )
    note = _mixed_perimeter_note(
        selected, candidates, [2022, 2023, 2024], "revenue", "Sanofi"
    )
    assert note is not None
    # The note lands in ``missing`` and is rendered as an evidence gap.
    from app.agents.nodes import _deterministic_summary

    plan = _plan_for_summary()
    _headline, summary = _deterministic_summary(plan, [], [], [], [note], False)
    assert "like-for-like" in summary.lower()


def _plan_for_summary():
    from app.agents.planner import ResearchPlan

    return ResearchPlan(
        intent="financial_comparison",
        company="Sanofi",
        metrics=["revenue"],
        periods=[2022, 2023, 2024],
        needs_financial=True,
    )


# ---------------------------------------------------------------------------
# 5. A regional question can never resolve to the group figure
# ---------------------------------------------------------------------------


def test_regional_question_picks_the_region_slice_over_the_group_total():
    from app.agents.nodes import _select_series

    group = _table_candidate(43070, fiscal_year=2023, document_id=DOC_2023, label="Total net sales")
    us = _table_candidate(
        18984,
        fiscal_year=2023,
        document_id=DOC_2023,
        label="Net sales - United States",
        scope="segment",
    )
    question = "What were Sanofi's net sales in the United States in FY2023?"
    selected = _select_series(
        [group, us], [2023], question, "revenue", allow_segments=True
    )
    assert selected == {2023: us}


def test_regional_question_ranks_a_bare_region_row_above_sales_wording():
    """Sanofi segment tables label rows "United States", not "Net sales - ..."."""
    from app.agents.nodes import _select_series

    group = _table_candidate(43070, fiscal_year=2023, document_id=DOC_2023)
    us = _table_candidate(
        18984, fiscal_year=2023, document_id=DOC_2023, label="United States", scope="segment"
    )
    question = "What were Sanofi's net sales in the United States in FY2023?"
    selected = _select_series(
        [group, us], [2023], question, "revenue", allow_segments=True
    )
    assert selected[2023].value == 18984


def test_regional_question_without_a_matching_slice_resolves_nothing():
    from app.agents.nodes import _select_series

    group = _table_candidate(43070, fiscal_year=2023, document_id=DOC_2023)
    question = "What were Sanofi's net sales in Japan in FY2023?"
    assert (
        _select_series([group], [2023], question, "revenue", allow_segments=True) == {}
    )


# ---------------------------------------------------------------------------
# 6. Footnote markers are never mistaken for a second merged column
# ---------------------------------------------------------------------------


def test_parenthesised_and_plain_footnote_markers_are_not_values():
    from app.tools.financial import extract_row_values

    assert extract_row_values("43,070 1") == [43070.0]
    assert extract_row_values("43,070(1)") == [43070.0]
    assert extract_row_values("43,070 (1)") == [43070.0]


def test_footnote_marker_in_a_value_cell_keeps_the_row():
    found = candidates_from_table(
        ["(\u20ac million)", "2023"],
        [["Total net sales", "43,070 1"]],
        aliases=["revenue", "net sales", "sales"],
        periods=[2023],
    )
    assert [round(candidate.value) for candidate in found] == [43070]


def test_single_numbered_label_line_keeps_a_multi_value_cell():
    """One "1." line item is not a merged segment cell."""
    found = candidates_from_table(
        ["(tCO2e)", "2024", "2019 % 2023"],
        [["1. Purchased goods and services", "15,000 12,000"]],
        aliases=["purchased goods"],
        periods=[2024],
    )
    assert [round(candidate.value) for candidate in found] == [15000]


# ---------------------------------------------------------------------------
# 7. Segment labels are Sanofi-specific only when they carry a separator
# ---------------------------------------------------------------------------


def test_segment_label_requires_a_separator_or_an_explicit_hierarchy_word():
    from app.tools.financial import is_segment_label

    assert not is_segment_label("Consumer Products")
    assert not is_segment_label("North America")
    assert not is_segment_label("Consumer Healthcare")
    assert is_segment_label("Net sales - United States")
    assert is_segment_label("Net sales - Europe")
    assert is_segment_label("Net sales - Consumer Healthcare")
    assert is_segment_label("Net sales - U.S.")
    assert is_segment_label("Pharmaceuticals segment")
    assert not is_segment_label("Total net sales - Europe")
    # A value-column header names its segment directly.
    assert is_segment_label("Europe", header=True)
    assert not is_segment_label("Europe")


def test_non_sanofi_region_and_consumer_rows_stay_consolidated():
    loreal = candidates_from_table(
        ["(\u20ac million)", "2024", "2023"],
        [["Consumer Products", "15,000", "14,500"]],
        aliases=["consumer products", "sales"],
        periods=[2024, 2023],
    )
    assert loreal
    assert all(candidate.scope is None for candidate in loreal)

    schneider = candidates_from_table(
        ["(\u20ac million)", "2024", "2023"],
        [["North America", "4,000", "3,800"]],
        aliases=["north america", "sales"],
        periods=[2024, 2023],
    )
    assert schneider
    assert all(candidate.scope is None for candidate in schneider)


def test_sanofi_slices_are_still_excluded_from_a_group_question():
    from app.agents.nodes import _select_series

    found = candidates_from_table(
        ["(\u20ac million)", "2023"],
        [
            ["Net sales - United States", "18,984"],
            ["Net sales - Europe", "10,392"],
        ],
        aliases=["revenue", "net sales", "sales"],
        periods=[2023],
    )
    assert found
    assert all(candidate.scope == "segment" for candidate in found)
    assert (
        _select_series(found, [2023], "What were Sanofi's net sales in FY2023?", "revenue")
        == {}
    )


# ---------------------------------------------------------------------------
# 8. The perimeter note states possibilities, not an invented cause
# ---------------------------------------------------------------------------


def _non_sanofi_restatement() -> list[FactCandidate]:
    return [
        _table_candidate(1000, fiscal_year=2023, document_id=DOC_2023, period=2023),
        _table_candidate(1100, fiscal_year=2024, document_id=DOC_2024, period=2023),
        _table_candidate(1200, fiscal_year=2024, document_id=DOC_2024, period=2024),
    ]


def test_non_sanofi_perimeter_note_does_not_assert_a_cause():
    from app.agents.nodes import _mixed_perimeter_note, _select_series

    candidates = _non_sanofi_restatement()
    selected = _select_series(candidates, [2023, 2024], "Compare net sales", "revenue")
    note = _mixed_perimeter_note(selected, candidates, [2023, 2024], "revenue", "L'Or\u00e9al")
    assert note is not None
    lowered = note.lower()
    assert "opella" not in lowered
    assert "may reflect a restatement, scope change or reclassification" in lowered
    assert "after a scope change" not in lowered


def test_perimeter_note_never_compares_values_in_incomparable_units():
    from app.agents.nodes import _mixed_perimeter_note

    chosen = _table_candidate(43070, fiscal_year=2023, document_id=DOC_2023, period=2023)
    current = _table_candidate(41081, fiscal_year=2024, document_id=DOC_2024, period=2024)
    margin = _table_candidate(
        50, fiscal_year=2024, document_id=DOC_2024, period=2023, unit="percent"
    )
    selected = {2023: chosen, 2024: current}
    assert (
        _mixed_perimeter_note(selected, [chosen, current, margin], [2023, 2024], "revenue", "Sanofi")
        is None
    )


def test_perimeter_note_is_computed_after_the_extraction_fallback(monkeypatch):
    from app.agents import nodes as nodes_module
    from app.agents.planner import ResearchPlan

    selected_2023 = _table_candidate(43070, fiscal_year=2023, document_id=DOC_2023, period=2023)
    prose_2022 = _table_candidate(
        42997, fiscal_year=2022, document_id=DOC_2022, period=2022, label="Net sales"
    )
    plan = ResearchPlan(
        intent="financial_comparison",
        company="Sanofi",
        metrics=["revenue"],
        periods=[2022, 2023],
        needs_financial=True,
    )
    tool = SimpleNamespace(
        compare_financial_periods=lambda payload: SimpleNamespace(candidates=[selected_2023])
    )
    state = {"plan": plan, "question": "Compare Sanofi's net sales", "missing": []}
    captured: dict[str, object] = {}

    monkeypatch.setattr(nodes_module, "_candidate_evidence", lambda ctx, candidate: None)
    monkeypatch.setattr(
        nodes_module, "_extract_facts_from_evidence", lambda *args, **kwargs: [prose_2022]
    )

    def fake_note(selected, candidates, periods, metric=None, company=None):
        captured["selected"] = dict(selected)
        captured["candidates"] = list(candidates)
        return "PERIMETER-NOTE"

    monkeypatch.setattr(nodes_module, "_mixed_perimeter_note", fake_note)

    result = nodes_module.financial_node(state, SimpleNamespace(tool=tool))

    # The prose-resolved FY2022 period is part of the series the note describes.
    assert set(captured["selected"]) == {2022, 2023}
    assert prose_2022 in captured["candidates"]
    assert "PERIMETER-NOTE" in result["missing"]


def test_company_name_containing_a_region_does_not_restrict_selection():
    from app.agents.nodes import _select_series

    group = _table_candidate(1000, fiscal_year=2023, document_id=DOC_2023)
    question = "What were Air France's net sales in FY2023?"
    assert _select_series(
        [group], [2023], question, "revenue", allow_segments=True, company="Air France"
    ) == {2023: group}


# ---------------------------------------------------------------------------
# 4. Flattened multi-year ESG rows (Sanofi FY2023 CSR p.55 vs FY2024 p.38)
# ---------------------------------------------------------------------------

# Layout extraction merges every year value into the first year column:
# 2023 | 2022 | 2019 Change ... and the row cell holds all three figures.
CSR_2023_COLUMNS = [
    "Greenhouse gases (Tonnes of CO2e)(a) 2",
    "",
    "2023",
    "2022",
    "2019 Change (baseline year) vs 2019 (%)",
    "",
]
CSR_2023_ROWS = [
    [
        "Direct emissions Scope 1 (b) Direct emissions from medical rep vehicle fleet "
        "Scope 2 (b) Indirect emissions (market based) Indirect Emissions (location based)",
        "",
        "297,700 43,294 109,367",
        "324,521 47,450 140,590",
        "367,074 -19 % 78,278 -45 % 286,381 -62 % 375,159 -9 %",
        "",
    ],
    ["", "", "341,643", "355,896", "", ""],
    ["Total (b) Scope 1 and 2 (market based)", "", "450,361 512,561 731,733", "", "", "-38 %"],
    ["", "CO2e Intensity in g /Turnover (c)", "10.5", "11.9", "20.3", "-48 %"],
]

STATEMENT_2024_COLUMNS = ["", "2024", "2019 2023 2022 (Baseline)", "% variation 2030 2045", ""]
STATEMENT_2024_ROWS = [
    ["Scope 1 GHG emissions", "", "", "", ""],
    [
        "Gross Scope 1 emissions (tCO2e) 2 Percentage of Scope 1 GHG emissions from "
        "regulated emission trading schemes (%)(a)",
        "298,485 12.0%",
        "332,470 362,136 436,420 -31.6 % 13.0 % 18.0 % 19.0 % -36.8 %",
        "",
        "",
    ],
    ["Scope 2 GHG emissions", "", "", "", ""],
    [
        "Gross location-based Scope 2 GHG emissions (tCO2e) 2 "
        "Gross market-based Scope 2 GHG emissions (tCO2e) 2",
        "318,252 75,864",
        "332,149 357,449 371,295 -14.3 % 90,752 139,941 271,349 -72.0 %",
        "",
        "",
    ],
    ["TOTAL SCOPE 1 & 2 (market-based) (tCO2e) 2", "374,349", "423,222 502,077 707,769 -47.1 %", "", "318,496"],
]

SCOPE_ALIASES = ["scope 1 and 2", "scope 1 & 2"]


def _scope_candidates(columns, rows, periods):
    return candidates_from_table(
        columns,
        rows,
        aliases=SCOPE_ALIASES,
        periods=periods,
        metric="scope1_2_emissions",
    )


def test_flattened_2023_csr_emissions_row_is_extracted():
    found = _scope_candidates(CSR_2023_COLUMNS, CSR_2023_ROWS, [2023, 2022, 2019])
    assert {(c.period, round(c.value)) for c in found} == {
        (2023, 450361),
        (2022, 512561),
        (2019, 731733),
    }


def test_flattened_2023_csr_row_contradicts_the_2024_restatement():
    from app.agents.nodes import _detect_numeric_contradictions

    csr = _scope_candidates(CSR_2023_COLUMNS, CSR_2023_ROWS, [2023])
    statement = _scope_candidates(STATEMENT_2024_COLUMNS, STATEMENT_2024_ROWS, [2023])
    assert {(c.period, round(c.value)) for c in csr} == {(2023, 450361)}
    assert {(c.period, round(c.value)) for c in statement} == {(2023, 423222)}

    def as_fact(candidate, document_id, title, page):
        return FactCandidate(
            period=candidate.period,
            value=candidate.value,
            unit=candidate.unit,
            currency=candidate.currency,
            document_id=document_id,
            document_title=title,
            document_doc_type=DocumentType.ESG_REPORT,
            document_fiscal_year=2023,
            row_label=candidate.row_label,
            column_header=candidate.column_header,
            page_number=page,
            quote=f"{candidate.row_label} | {candidate.column_header} | {candidate.value:g}",
            source_kind="table",
            confidence=candidate.confidence,
        )

    contradictions = _detect_numeric_contradictions(
        {
            "scope1_2_emissions": [
                as_fact(csr[0], DOC_2023, "2023 CSR", 55),
                as_fact(statement[0], DOC_2024, "2024 Sustainability Statement", 38),
            ]
        }
    )
    assert len(contradictions) == 1
    assert {contradictions[0].source_a.value, contradictions[0].source_b.value} == {
        450361.0,
        423222.0,
    }
