import math
import re
import unicodedata
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from app.schemas.research import VarianceOutput

METRIC_ALIASES: dict[str, list[str]] = {
    "revenue": [
        "revenue", "revenues", "net sales", "total sales", "sales", "turnover",
        "consolidated revenue", "total revenue", "net revenue",
    ],
    "net_income": [
        "net income", "net profit", "profit for the year", "profit for the period",
        "net income group share", "net income attributable", "net profit group share",
        "profit attributable to owners", "net earnings",
    ],
    "operating_income": [
        "operating income", "operating profit", "ebit", "recurring operating income",
        "current operating income", "operating result",
    ],
    "ebitda": ["ebitda", "adjusted ebitda", "operating ebitda"],
    "gross_margin": ["gross margin", "gross profit"],
    "net_margin": ["net margin", "net profitability"],
    "operating_margin": ["operating margin", "recurring operating margin"],
    "eps": [
        "earnings per share", "eps", "net income per share", "basic earnings per share",
        "diluted earnings per share",
    ],
    "dividend": ["dividend per share", "dividend", "dividends"],
    "capex": [
        "capital expenditure", "capital expenditures", "capex", "investments in property",
        "investment in property", "capital spending",
    ],
    "employees": [
        "employees", "employee", "workforce", "headcount", "total employees",
        "number of employees", "permanent employees", "staff",
    ],
    "scope1_2_emissions": [
        "scope 1 and 2", "scope 1 & 2", "scope 1+2", "scope 1 and scope 2",
        "scope 1 & scope 2", "direct and indirect emissions",
    ],
    "scope1_emissions": ["scope 1", "gross scope 1", "direct emissions"],
    "scope2_emissions": ["scope 2", "indirect emissions"],
    "scope3_emissions": ["scope 3", "scope 3 emissions", "value chain emissions"],
    "energy_consumption": ["energy consumption", "energy use", "total energy"],
    "renewable_electricity": [
        "renewable electricity", "renewable energy", "electricity from renewable",
    ],
    "gender_diversity": [
        "women in management", "gender diversity", "women representation",
        "percentage of women", "women in leadership",
    ],
    "co2_emissions": [
        "co2 emissions", "carbon emissions", "greenhouse gas emissions", "ghg emissions",
        "carbon footprint",
    ],
    "rd_spending": ["research and development", "r&d", "r&d expenses", "research & development"],
    "free_cash_flow": ["free cash flow", "operating free cash flow"],
    "roce": ["return on capital employed", "roce"],
    "roe": ["return on equity", "roe"],
}

METRIC_LABELS: dict[str, str] = {
    "revenue": "Revenue",
    "net_income": "Net income",
    "operating_income": "Operating income",
    "ebitda": "EBITDA",
    "gross_margin": "Gross margin",
    "net_margin": "Net margin",
    "operating_margin": "Operating margin",
    "eps": "Earnings per share",
    "dividend": "Dividend per share",
    "capex": "Capital expenditure",
    "employees": "Employees",
    "scope1_2_emissions": "Scope 1 and 2 emissions",
    "scope1_emissions": "Scope 1 emissions",
    "scope2_emissions": "Scope 2 emissions",
    "scope3_emissions": "Scope 3 emissions",
    "energy_consumption": "Energy consumption",
    "renewable_electricity": "Renewable electricity",
    "gender_diversity": "Gender diversity",
    "co2_emissions": "CO2 emissions",
    "rd_spending": "R&D spending",
    "free_cash_flow": "Free cash flow",
    "roce": "ROCE",
    "roe": "ROE",
}


def normalize_metric(metric: str) -> str:
    text = unicodedata.normalize("NFKD", metric.lower()).encode("ascii", "ignore").decode()
    text = re.sub(r"[^a-z0-9&+ ]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    for canonical, aliases in METRIC_ALIASES.items():
        for alias in aliases:
            if re.search(rf"\b{re.escape(alias)}\b", text):
                return canonical
    return text.replace(" ", "_")[:80]


def metric_aliases(metric: str) -> tuple[str, list[str]]:
    canonical = normalize_metric(metric)
    return canonical, METRIC_ALIASES.get(canonical, [metric])


def metric_label(metric: str) -> str:
    canonical = normalize_metric(metric)
    return METRIC_LABELS.get(canonical, metric)


YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
# A number is either in scientific notation ("3.82263e+06", emitted by some PDF
# table extractors), grouped with commas/apostrophes ("48,200"), grouped with
# single spaces/NBSP where every group but the first is exactly three digits
# ("41 635"), or a bare integer. A space never continues a comma-grouped number
# so adjacent values ("48,200 45,000") stay separate.
_NUMBER_BODY = (
    r"(?:\d+(?:[.,]\d+)?[eE][+-]?\d+"
    r"|\d{1,3}(?:[,\u00a0']\d{3})+(?:[.,]\d+)?"
    r"|\d{1,3}(?:[ \u00a0\u202f\u2009]\d{3})+(?:[.,]\d+)?"
    r"|\d+(?:[.,]\d+)?)"
)
NUMBER_RE = re.compile(rf"(?<![\w.])[-−–]?\(?\s*(?:[€$£¥]\s*)?{_NUMBER_BODY}\s*%?\s*\)?")


def parse_number(raw: str | None) -> float | None:
    """Parse English/European formatted numbers, incl. parentheses negatives."""
    if raw is None:
        return None
    text = str(raw).strip()
    if not text or text.lower() in {"-", "—", "–", "n.a.", "na", "n/a", "nil"}:
        return None
    negative = text.strip().startswith("(") and text.strip().endswith(")")
    text = text.replace("(", "").replace(")", "")
    # Thin, narrow and non-breaking spaces are thousands separators in modern
    # annual reports ("41 081", "41\u202f081", "41\u2009081").
    text = re.sub(r"[€$£¥%'\s\u00a0\u202f\u2009]", "", text)
    text = text.replace("−", "-").replace("–", "-")
    if not text or not re.search(r"\d", text):
        return None
    # Scientific notation from PDF table extractors ("3.82263e+06"): a comma
    # separates the decimal part, never thousands.
    exponent_match = re.fullmatch(r"(-?)(\d+)(?:[.,](\d+))?[eE]([+-]?\d+)", text)
    if exponent_match:
        sign, integer, fraction, exponent = exponent_match.groups()
        value = float(f"{integer}.{fraction or 0}e{exponent}")
        if sign:
            value = -value
        return -value if negative else value
    if "," in text and "." in text:
        if text.rfind(",") > text.rfind("."):
            text = text.replace(".", "").replace(",", ".")
        else:
            text = text.replace(",", "")
    elif "," in text:
        parts = text.split(",")
        if len(parts) == 2 and len(parts[1]) in (1, 2):
            text = text.replace(",", ".")
        else:
            text = text.replace(",", "")
    elif "." in text:
        parts = text.split(".")
        if len(parts) > 2:
            text = "".join(parts)
    try:
        value = float(text)
    except ValueError:
        match = re.search(r"-?\d+(?:\.\d+)?", text)
        if not match:
            return None
        value = float(match.group(0))
    return -value if negative else value


_CELL_NUMBER_RE = re.compile(
    r"[-−–]?\(?\s*[€$£¥]?\s*\d[\d,.'\u00a0\u202f\u2009]*(?:[.,]\d+)?\s*\)?"
)


_ROW_VALUE_RE = re.compile(
    r"(?<![\w.])[-−–]?\(?\s*[€$£¥]?\s*\d[\d,.'\u00a0\u202f\u2009]*(?:[.,]\d+)?\s*\)?"
    # A percent sign must discard its whole number, never a prefix of it. The
    # three guards reject a match that leaves number material behind:
    #   (?![\d,.'\u00a0\u202f\u2009])        "20%"  -> not "2"
    #   (?!\s*%)                             "0.2 %" -> not "0"
    #   (?!\s*[.,'\u00a0\u202f\u2009]\s*\d)  "3 . 8 %" -> not "3" at a spaced separator
    r"(?![\d,.'\u00a0\u202f\u2009])(?!\s*%)(?!\s*[.,'\u00a0\u202f\u2009]\s*\d)"
)


def extract_row_values(text: str, *, is_scope: bool = False) -> list[float]:
    """Values embedded in a merged table-row label.

    Layout extraction sometimes merges the year columns into the label cell
    ("Total net sales 43,070 42,997 +0.2% +5.3%"). This helper keeps candidate
    amounts, drops percentages and reporting years, and discards small integer
    tokens: footnote references ("43,070 1", "43,070(1)") and the 1/2/3 of
    "Scope 1 and 2" are markers, never reported amounts in these tables.

    ``is_scope`` is kept for callers that know the row lists scopes; the
    small-integer guard now always applies, so the flag no longer changes the
    result.
    """
    values: list[float] = []
    for match in _ROW_VALUE_RE.finditer(text):
        value = parse_number(match.group(0))
        if value is None:
            continue
        if 2015 <= abs(value) <= 2030 and float(value).is_integer():
            continue
        if float(value).is_integer() and 0 < abs(value) < 10:
            # A bare non-zero integer below ten is a footnote marker or a
            # scope label, not an amount: "43,070 1", "43,070(1)",
            # "Scope 1 and 2". Zero stays: ESG rows legitimately report 0.
            continue
        values.append(value)
    return values


def parse_cell_number(raw: str | None) -> float | None:
    """Parse the first value in a table cell.

    Annual-report tables often merge a value and a percentage into one cell
    ("41,081 100.0%") because layout extraction loses a column boundary. Keep
    the first number and ignore the percentage suffix.
    """
    if raw is None:
        return None
    text = str(raw).strip()
    before_percent = text.split("%", 1)[0]
    match = _CELL_NUMBER_RE.search(before_percent)
    if not match:
        return None
    return parse_number(match.group(0))


def extract_numbers(text: str) -> list[float]:
    values: list[float] = []
    for match in NUMBER_RE.finditer(text):
        value = parse_number(match.group(0))
        if value is not None:
            values.append(value)
    # Reporting years attached to labels (FY2022) are relevant context even
    # though they are not financial amounts.
    for year in re.findall(r"(?<!\d)(20[12]\d)(?!\d)", text):
        value = float(year)
        if value not in values:
            values.append(value)
    return values


def format_value(value: float) -> str:
    """Human-readable amount: comma-grouped decimals, never scientific notation.

    ``3.82263e+06`` becomes ``3,822,627`` and ``3_822_627.5`` becomes
    ``3,822,627.5``; tiny values expand to plain decimals (``1e-07`` becomes
    ``0.0000001``) so a research claim never carries ``e+`` notation.
    """
    number = float(value)
    if not math.isfinite(number):
        return f"{number:g}"
    if number == 0:
        return "0"
    if abs(number) >= 1000:
        text = f"{number:,.6f}"
        return text.rstrip("0").rstrip(".") if "." in text else text
    # Decimal(repr(...)) expands exponent notation into plain digits, which
    # ``f"{number:g}"`` does not for small values.
    text = format(Decimal(repr(number)), "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def numbers_match(a: float, b: float, tolerance: float = 0.01) -> bool:
    if a == b:
        return True
    if abs(a - b) <= 1e-6:
        return True
    if abs(a) < 1e-9 or abs(b) < 1e-9:
        return False
    return abs(a - b) / max(abs(a), abs(b)) <= tolerance


def detect_unit(text: str) -> tuple[str | None, str | None]:
    """Best-effort unit/currency hints from headers or surrounding text."""
    lowered = text.lower()
    currency = None
    for token, code in (("€", "EUR"), ("eur", "EUR"), ("$", "USD"), ("usd", "USD"), ("£", "GBP")):
        if token in lowered:
            currency = code
            break
    unit = None
    # Kilo/mega tonnes must be tested before plain tonnes: "ktCO2e" does not
    # match a word-bounded "tco2e", but the order keeps the intent explicit.
    if re.search(r"\b(mtco2e?|megatonnes?|megatons?)\b", lowered):
        unit = "MtCO2e"
    elif re.search(r"\b(ktco2e?|kilotonnes?|kilotons?)\b", lowered):
        unit = "ktCO2e"
    elif re.search(r"\b(tco2e|tco2|co2e)\b", lowered):
        unit = "tCO2e"
    elif re.search(r"\b(bn|billion|billions)\b", lowered):
        unit = "billion"
    elif re.search(r"\b(m|mn|million|millions)\b", lowered):
        unit = "million"
    elif re.search(r"\b(thousand|thousands|k)\b", lowered):
        unit = "thousand"
    elif "%" in text or re.search(r"\bpercent|percentage\b", lowered):
        unit = "percent"
    return unit, currency


# ---------------------------------------------------------------------------
# Unit normalization and common-base canonicalization
# ---------------------------------------------------------------------------

#: Spelling variants that reach the pipeline, mapped to one canonical token.
UNIT_ALIASES: dict[str, str] = {
    "%": "percent",
    "pct": "percent",
    "percentage": "percent",
    "percent": "percent",
    "m": "million",
    "mn": "million",
    "million": "million",
    "millions": "million",
    "bn": "billion",
    "billion": "billion",
    "billions": "billion",
    "k": "thousand",
    "thousand": "thousand",
    "thousands": "thousand",
    "tco2e": "tCO2e",
    "tco2": "tCO2e",
    "ktco2e": "ktCO2e",
    "kt": "ktCO2e",
    "mtco2e": "MtCO2e",
}

#: A missing unit is not a dimension; it takes the metric's default scale.
_ABSENT_UNITS = frozenset({"", "-", "—", "–", "n.a.", "na", "n/a"})

#: Metrics measured in tonnes of CO2 equivalent.
EMISSIONS_METRICS = frozenset(
    {
        "scope1_2_emissions",
        "scope1_emissions",
        "scope2_emissions",
        "scope3_emissions",
        "co2_emissions",
    }
)

#: Metrics measured as a raw headcount.
COUNT_METRICS = frozenset({"employees"})

#: Money is compared in millions: a unitless figure is read at face value.
_MONEY_SCALE_MILLION = {"thousand": 1e-3, "million": 1.0, "billion": 1e3}
_COUNT_SCALE = {"thousand": 1e3, "million": 1e6, "billion": 1e9}
_EMISSIONS_SCALE_TONNES = {"tCO2e": 1.0, "ktCO2e": 1e3, "MtCO2e": 1e6}
# "million" on an emissions metric means millions of tonnes.
_EMISSIONS_FROM_MONEY_SCALE = {"thousand": 1e3, "million": 1e6, "billion": 1e9}


def normalize_unit(unit: str | None) -> str | None:
    """Canonical spelling of a unit, or ``None`` when no unit was reported."""
    if unit is None:
        return None
    text = str(unit).strip()
    lowered = text.lower()
    if lowered in _ABSENT_UNITS:
        return None
    if lowered in UNIT_ALIASES:
        return UNIT_ALIASES[lowered]
    # Unknown units are kept (lower-cased) so identical units still compare and
    # different ones stay explicitly incompatible.
    return lowered


@dataclass(frozen=True)
class CanonicalValue:
    """A value expressed on its metric's common base.

    ``dimension`` is the comparability key: two values may only be compared
    when their dimensions match (``money``, ``emissions``, ``count``,
    ``percent`` or ``unit:<name>``). ``unit`` is the display unit of the base.
    """

    value: float
    dimension: str
    unit: str | None
    currency: str | None = None


def canonicalize_value(
    value: float,
    unit: str | None,
    currency: str | None,
    metric: str | None = None,
) -> CanonicalValue:
    """Express ``value`` on the base scale of its metric.

    * money: millions (a unitless currency figure is read in millions);
    * emissions: tonnes of CO2 equivalent;
    * employees: a raw headcount;
    * percent: unchanged;
    * an unrecognized unit keeps its magnitude and becomes its own dimension.
    """
    canonical = normalize_unit(unit)
    category = normalize_metric(metric) if metric else ""
    if canonical == "percent":
        return CanonicalValue(float(value), "percent", "percent", currency)
    if canonical in _EMISSIONS_SCALE_TONNES:
        return CanonicalValue(
            float(value) * _EMISSIONS_SCALE_TONNES[canonical], "emissions", "tCO2e", currency
        )
    is_emissions = category in EMISSIONS_METRICS
    is_count = category in COUNT_METRICS
    if canonical is None:
        if is_emissions:
            return CanonicalValue(float(value), "emissions", "tCO2e", currency)
        if is_count:
            return CanonicalValue(float(value), "count", None, currency)
        return CanonicalValue(float(value), "money", "million", currency)
    if canonical in _MONEY_SCALE_MILLION:
        if is_emissions:
            return CanonicalValue(
                float(value) * _EMISSIONS_FROM_MONEY_SCALE[canonical],
                "emissions",
                "tCO2e",
                currency,
            )
        if is_count:
            return CanonicalValue(
                float(value) * _COUNT_SCALE[canonical], "count", None, currency
            )
        return CanonicalValue(
            float(value) * _MONEY_SCALE_MILLION[canonical], "money", "million", currency
        )
    return CanonicalValue(float(value), f"unit:{canonical}", canonical, currency)


#: A CAC40 headcount is never below a thousand people nor above two million.
#: A figure outside that band is a liability, an audit count or a monetary
#: amount that happens to sit on a row whose label mentions employees.
EMPLOYEE_HEADCOUNT_MIN = 1_000
EMPLOYEE_HEADCOUNT_MAX = 2_000_000


def plausible_headcount(
    value: float | None, unit: str | None = None, currency: str | None = None
) -> bool:
    """Is ``value`` a plausible employee headcount once its unit is applied?"""
    if value is None:
        return False
    canonical = canonicalize_value(value, unit, currency, "employees").value
    return EMPLOYEE_HEADCOUNT_MIN <= canonical <= EMPLOYEE_HEADCOUNT_MAX


def plausible_value(
    metric: str | None,
    value: float | None,
    unit: str | None = None,
    currency: str | None = None,
) -> bool:
    """Is ``value`` in the plausible range for ``metric``?

    Only headcounts have a range guard today: revenue, income and emissions
    vary by orders of magnitude across companies, but a headcount cannot be a
    few hundred or a hundred million.
    """
    if value is None:
        return False
    if normalize_metric(metric or "") == "employees":
        return plausible_headcount(value, unit, currency)
    return True


def are_comparable(a: CanonicalValue, b: CanonicalValue) -> bool:
    """May these two canonical values be compared at all?

    A percentage is never comparable with an absolute amount, and figures in two
    different currencies are never reconciled.
    """
    if a.dimension != b.dimension:
        return False
    return not (a.currency and b.currency and a.currency != b.currency)



def extract_year_columns(header: list[str]) -> dict[int, list[int]]:
    mapping: dict[int, list[int]] = {}
    for idx, cell in enumerate(header):
        # "2019 Change (baseline year) vs 2019 (%)" names the same year twice;
        # a duplicated period would misalign every positional value mapping.
        years = sorted({int(y) for y in YEAR_RE.findall(cell or "")}, reverse=True)
        if years:
            mapping[idx] = years
    return mapping


def _cell_values(text: str) -> list[float]:
    """All non-percentage numeric values in a table cell."""
    return extract_row_values(text, is_scope=False)


# A table value cell holds only a number, optional sign/parentheses, an
# optional currency symbol and separators. Anything with words is prose.
_VALUE_CELL_RE = re.compile(
    r"^[\s\u00a0]*[-−–+]?[\s\u00a0]*\(?[\s\u00a0]*[€$£¥]?[\s\u00a0]*[\d.,'\u00a0 ]+\)?[\s\u00a0]*$"
)


def _normalized_label(cell: str) -> str:
    return re.sub(r"\s+", " ", str(cell or "").lower().replace("&", " and "))


def _label_column(cells: list[str], aliases: list[str]) -> tuple[int, list[str]]:
    """Index and aliases of the cell holding the metric label.

    Layout extraction does not always keep the label in the first column: in a
    transposed table the metric name sits in the first cell while the header
    row starts with the reporting years. Match the aliases cell by cell and
    fall back to column 0 (the historical assumption) when nothing matches.
    """
    for idx, cell in enumerate(cells):
        label_clean = _normalized_label(cell)
        matched = [a for a in aliases if re.search(rf"\b{re.escape(a.lower())}\b", label_clean)]
        if matched:
            return idx, matched
    return 0, []


#: Words that identify a table header/row as a geographic or business
#: segment. A merged segment table (Sanofi FY2022 20-F p.281) hides its column
#: labels in the header row, so the value's own column header is just "2022".
_SEGMENT_TERM = (
    r"(?:europe|france|united\s+states|u\.s\.|north\s+america|latin\s+america|"
    r"other\s+countries|rest\s+of\s+the\s+world|americas|asia|africa|middle\s+east|"
    r"china|japan|emea|region|regional|segment|division|business\s+unit|"
    r"by\s+product|by\s+geography|consumer(?:\s+healthcare)?|pharmaceuticals?|"
    r"vaccines?|biopharma|specialty\s+care|general\s+medicines|healthcare|generics|"
    r"animal\s+health)"
)

#: A row label only names a segment when it separates the segment from the
#: metric ("Net sales - Europe", "(Europe)", "Net sales: Europe"). A bare
#: "Consumer Products" or "North America" row can be a consolidated line for a
#: company whose reporting is organised that way (L'Oréal, Schneider), so it
#: must never be silenced. Header cells may name a segment directly: a value
#: column headed "Europe" *is* the segment.
SEGMENT_LABEL_RE = re.compile(
    rf"(?:^|[\s\-–—:|(]){_SEGMENT_TERM}\s*\)"
    r"|[-–—:|]\s*"
    # No trailing ``\b``: "Net sales - U.S." ends the label on a period.
    rf"{_SEGMENT_TERM}(?![a-z])",
    re.IGNORECASE,
)

#: An explicit hierarchy word is unambiguous even without a separator
#: ("Pharmaceuticals segment", "Consumer Healthcare division").
_EXPLICIT_SEGMENT_WORD_RE = re.compile(
    r"\b(?:segments?|divisions?|business\s+units?)\b", re.IGNORECASE
)

_BARE_SEGMENT_TERM_RE = re.compile(rf"(?<![a-z]){_SEGMENT_TERM}(?![a-z])", re.IGNORECASE)


#: A row that labels the group total inside a segment table ("Total net
#: sales", "Group", "Consolidated") is not a slice and must stay eligible as
#: the consolidated figure.
_GROUP_TOTAL_RE = re.compile(
    r"\b(?:total|group|consolidated|sanofi)\b", re.IGNORECASE
)


def is_segment_label(text: str | None, *, header: bool = False) -> bool:
    """Does this header/row label name a region or business segment?

    Row labels need a separator or an explicit hierarchy word, and a
    group-total row ("Total net sales") is never a slice. ``header=True``
    accepts a bare segment name because a value column headed "Europe" is the
    segment itself.
    """
    value = str(text or "")
    if not value.strip():
        return False
    if _GROUP_TOTAL_RE.search(value):
        # "Total net sales", "Sanofi group": a group-total row is not a slice.
        return False
    if _EXPLICIT_SEGMENT_WORD_RE.search(value):
        return True
    if SEGMENT_LABEL_RE.search(value):
        return True
    return header and bool(_BARE_SEGMENT_TERM_RE.search(value))


def _segment_terms(text: str | None) -> set[str]:
    """Every segment word in ``text``, used to recognise a multi-label header."""
    return {
        match.group(0).lower()
        for match in _BARE_SEGMENT_TERM_RE.finditer(str(text or ""))
    }


def _segment_table(header: list[str], rows: list[Any]) -> bool:
    """Is this table a regional/business-segment breakdown?

    The header alone is enough when it names a region. The first row is treated
    as a merged header only when it names at least two segments: a single
    segment word can be a legitimate data row ("Consumer Products"), two
    side-by-side labels are a header.
    """
    if any(is_segment_label(cell, header=True) for cell in header):
        return True
    if not rows:
        return False
    first = rows[0]
    cells = list(first) if isinstance(first, (list, tuple)) else [first]
    matched: set[str] = set()
    for cell in cells:
        matched |= _segment_terms(cell)
    return len(matched) >= 2


@dataclass
class TableRowCandidate:
    period: int
    value: float
    row_label: str
    column_header: str
    unit: str | None
    currency: str | None
    confidence: float
    #: ``segment`` marks a slice (geography or business unit) that must not be
    #: read as the consolidated group figure. Set here, where the table header
    #: is available, rather than only from the value column.
    scope: str | None = None


def _transposed_candidates(
    cells: list[str],
    *,
    label_idx: int,
    label: str,
    year_columns: dict[int, list[int]],
    header: list[str],
    periods: list[int],
    caption: str | None,
    caption_unit: str | None,
    caption_currency: str | None,
) -> list[TableRowCandidate]:
    """Map a transposed row (label first, then one value per year header).

    When the header starts with a reporting year, header column indices no
    longer line up with the row cells: the values are offset by one. Pair them
    positionally, but only when the number of distinct values matches the
    number of year headers exactly. Anything else (merged cells, missing or
    unparsable values) is ambiguous, so the row is skipped instead of shifted.
    """
    years = [
        year
        for _, values in sorted(year_columns.items())
        for year in sorted(values, reverse=True)
    ]
    values: list[float] = []
    for idx, cell in enumerate(cells):
        if idx == label_idx:
            continue
        text = str(cell or "").strip()
        if not text:
            continue
        if "%" in text:
            # Growth / percentage column, not a reporting year.
            continue
        if not _VALUE_CELL_RE.match(text):
            # Narrative text or footnote markers: the column alignment of this
            # row is not a table row, so mapping values would be a guess.
            return []
        cell_values = _cell_values(text)
        if len(cell_values) != 1:
            return []
        values.append(cell_values[0])
    if not values or len(values) != len(years):
        return []
    unit, currency = detect_unit(" ".join([caption or "", *header]))
    output: list[TableRowCandidate] = []
    for value, period in zip(values, years, strict=True):
        if periods and period not in periods:
            continue
        output.append(
            TableRowCandidate(
                period=period,
                value=value,
                row_label=label,
                column_header=str(period),
                unit=unit or caption_unit,
                currency=currency or caption_currency,
                confidence=0.7,
            )
        )
    return output


def _flattened_year_row(
    cells: list[str],
    *,
    label: str,
    label_idx: int,
    year_columns: dict[int, list[int]],
    header: list[str],
    periods: list[int],
    caption: str | None,
    caption_unit: str | None,
    caption_currency: str | None,
    segment_table: bool,
) -> list[TableRowCandidate]:
    """Recover a row whose year values were merged into one year cell.

    Layout extraction sometimes collapses every reporting-year figure into the
    first year column ("450,361 512,561 731,733") and leaves the remaining year
    columns empty, with only a percentage/change column populated (Sanofi FY2023
    CSR p.55). Only that exact shape is accepted: one value-bearing year cell
    whose value count matches the year headers, plus at least one percentage
    change column proving the empty columns are not omitted years. Segment
    tables and any other shape stay ambiguous and produce nothing.
    """
    if segment_table or len(year_columns) < 2:
        return []
    value_cell: tuple[int, str] | None = None
    for col_idx in year_columns:
        if col_idx == label_idx or col_idx >= len(cells):
            continue
        text = str(cells[col_idx] or "").strip()
        if not text:
            continue
        if "%" in text:
            continue
        if value_cell is not None:
            # More than one year column carries values: a normal row, not a
            # collapsed one. Let the standard per-column path handle it.
            return []
        value_cell = (col_idx, text)
    # A percentage change column can sit outside the detected year columns
    # (the layout merged it one cell past the year headers).
    saw_change_column = any(
        "%" in str(cell or "") for idx, cell in enumerate(cells) if idx != label_idx
    )
    if value_cell is None or not saw_change_column:
        return []
    col_idx, text = value_cell
    if not _VALUE_CELL_RE.match(text):
        return []
    values = _cell_values(text)
    years = [
        year
        for _, column_years in sorted(year_columns.items())
        for year in sorted(column_years, reverse=True)
    ]
    if len(values) < 2 or len(values) != len(years):
        return []
    unit_text = " ".join([caption or "", header[0] if header else "", header[col_idx]])
    unit, currency = detect_unit(unit_text)
    output: list[TableRowCandidate] = []
    for value, period in zip(values, years, strict=True):
        if periods and period not in periods:
            continue
        output.append(
            TableRowCandidate(
                period=period,
                value=value,
                row_label=label,
                column_header=str(period),
                unit=unit or caption_unit,
                currency=currency or caption_currency,
                confidence=0.75,
            )
        )
    return output


def candidates_from_table(
    columns: list[Any],
    rows: list[Any],
    *,
    aliases: list[str],
    periods: list[int],
    caption: str | None = None,
    metric: str | None = None,
) -> list[TableRowCandidate]:
    header = [str(c or "") for c in (columns or [])]
    if not header and rows:
        header = [str(c or "") for c in rows[0]]
    year_columns = extract_year_columns(header)
    if not year_columns:
        return []
    segment_table = _segment_table(header, rows)
    caption_unit, caption_currency = detect_unit(caption or "")
    output: list[TableRowCandidate] = []
    for row in rows:
        cells = [str(c or "") for c in row]
        if not cells:
            continue
        label_idx, matched_aliases = _label_column(cells, aliases)
        if not matched_aliases:
            continue
        label = cells[label_idx]
        label_clean = _normalized_label(label)
        produced = False
        ambiguous_cell = False
        if label_idx in year_columns:
            transposed = _transposed_candidates(
                cells,
                label_idx=label_idx,
                label=label,
                year_columns=year_columns,
                header=header,
                periods=periods,
                caption_unit=caption_unit,
                caption_currency=caption_currency,
                caption=caption,
            )
            output.extend(transposed)
            produced = bool(transposed)
        else:
            flattened = _flattened_year_row(
                cells,
                label=label,
                label_idx=label_idx,
                year_columns=year_columns,
                header=header,
                periods=periods,
                caption=caption,
                caption_unit=caption_unit,
                caption_currency=caption_currency,
                segment_table=segment_table,
            )
            if flattened:
                output.extend(flattened)
                continue
            # Avoid section headers that have no numeric cells.
            for col_idx, years in year_columns.items():
                if col_idx >= len(cells):
                    continue
                raw_value = cells[col_idx]
                if label_idx != 0 and not _VALUE_CELL_RE.match(raw_value.strip()):
                    # The label was not in the first column, so a prose cell
                    # here means this is not a reliable table row.
                    continue
                unit_text = " ".join(
                    [caption or "", header[0] if header else "", header[col_idx]]
                )
                unit, currency = detect_unit(unit_text)
                if len(years) == 1:
                    period = years[0]
                    if periods and period not in periods:
                        continue
                    # A single-year cell can hide several merged segment
                    # columns ("30,688 7,229 5,080 — 42,997"): the first
                    # number is a business unit, never the consolidated total.
                    # Skip such a row instead of guessing which number is the
                    # group figure. A numbered label line ("1. Purchased goods
                    # and services", even a single one) is not a merged header:
                    # its figures belong to label lines, so keep the leading
                    # value. Footnote markers are already stripped above.
                    values = extract_row_values(raw_value)
                    numbered_lines = len(re.findall(r"\b\d{1,2}\.\s", label))
                    if len({round(v, 4) for v in values}) > 1 and (
                        segment_table or numbered_lines < 1
                    ):
                        ambiguous_cell = True
                        break
                    value = parse_cell_number(raw_value)
                    if value is None:
                        continue
                    output.append(
                        TableRowCandidate(
                            period=period,
                            value=value,
                            row_label=label,
                            column_header=header[col_idx],
                            unit=unit or caption_unit,
                            currency=currency or caption_currency,
                            confidence=0.9 if len(matched_aliases) == 1 else 0.8,
                        )
                    )
                    produced = True
                    continue
                # A single cell can contain several years and values (common in
                # ESG summary tables). Reports list the most recent year first.
                values = _cell_values(raw_value)
                for value, period in zip(values, sorted(years, reverse=True), strict=False):
                    if periods and period not in periods:
                        continue
                    output.append(
                        TableRowCandidate(
                            period=period,
                            value=value,
                            row_label=label,
                            column_header=header[col_idx],
                            unit=unit or caption_unit,
                            currency=currency or caption_currency,
                            confidence=0.65,
                        )
                    )
                    produced = True
        if ambiguous_cell:
            # Never fall back to reading the row label's numbers: the cell's
            # figures cannot be mapped to a column or a label line.
            continue
        if produced or not year_columns:
            continue
        if label_idx != 0:
            # The label was found outside the first column, so values merged
            # into the label cell cannot be mapped to years reliably.
            continue
        # Fallback for rows whose year cells were merged into the label cell.
        is_scope = "scope" in label_clean
        merged_values = extract_row_values(label, is_scope=is_scope)
        ordered_years = [
            year
            for _, years in sorted(year_columns.items())
            for year in sorted(years, reverse=True)
        ]
        for value, period in zip(merged_values, ordered_years, strict=False):
            if periods and period not in periods:
                continue
            unit_text = " ".join([caption or "", header[0] if header else ""])
            unit, currency = detect_unit(unit_text)
            output.append(
                TableRowCandidate(
                    period=period,
                    value=value,
                    row_label=label,
                    column_header=str(period),
                    unit=unit or caption_unit,
                    currency=currency or caption_currency,
                    confidence=0.6,
                )
            )
    for candidate in output:
        label = _normalized_label(candidate.row_label)
        if is_segment_label(label) or is_segment_label(
            candidate.column_header, header=True
        ):
            candidate.scope = "segment"
        elif segment_table and not _GROUP_TOTAL_RE.search(label):
            # In a segment breakdown an unlabelled row ("Net sales" over
            # "Pharmaceuticals Vaccines ...") is a slice; a row that names the
            # group total ("Total net sales") is not.
            candidate.scope = "segment"
    if metric:
        # A label such as "Employee-related liabilities" plus a flattened value
        # cell can satisfy the alias match while the figure is anything but a
        # headcount; the value's own magnitude must be plausible too.
        output = [
            candidate
            for candidate in output
            if plausible_value(metric, candidate.value, candidate.unit, candidate.currency)
        ]
    return output


def calculate_variance(
    previous_value: float, current_value: float, decimals: int = 2
) -> VarianceOutput:
    absolute = round(current_value - previous_value, decimals)
    if previous_value == 0:
        percentage = None
    else:
        percentage = round((current_value - previous_value) / abs(previous_value) * 100, decimals)
    if absolute > 0:
        direction = "increase"
    elif absolute < 0:
        direction = "decrease"
    else:
        direction = "unchanged"
    return VarianceOutput(
        previous_value=previous_value,
        current_value=current_value,
        absolute_change=absolute,
        percentage_change=percentage,
        direction=direction,
    )
