from app.agents.llm import LLMResult
from app.agents.planner import CorpusContext, heuristic_plan, plan_research

CORPUS = CorpusContext(
    companies={
        "Schneider Electric": [2022, 2023, 2024],
        "LVMH": [2022, 2023, 2024],
        "TotalEnergies": [2022, 2023, 2024],
    },
    doc_types=["annual_report", "esg_report"],
)

SANOFI_CORPUS = CorpusContext(
    companies={"Sanofi": [2022, 2023, 2024]},
    doc_types=["annual_report", "esg_report", "presentation"],
)


class _StubPlanLLM:
    """Configured planner stub returning a canned JSON plan."""

    configured = True
    model = "stub-plan"

    def __init__(self, plan: dict) -> None:
        self.plan = plan

    def complete_json(
        self,
        *,
        system: str,
        user: str,
        max_tokens: int = 2000,
        temperature: float | None = None,
    ) -> LLMResult:
        return LLMResult(data=self.plan, raw_text="{}", model=self.model, latency_ms=0.0)


def test_planner_detects_company_metric_periods():
    plan = heuristic_plan(
        "Compare Schneider Electric revenue across FY2022, FY2023 and FY2024.", CORPUS
    )
    assert plan.company == "Schneider Electric"
    assert "revenue" in plan.metrics
    assert plan.periods == [2022, 2023, 2024]
    assert plan.intent == "financial_comparison"
    assert plan.needs_financial
    assert not plan.out_of_scope


def test_planner_esg_intent():
    plan = heuristic_plan(
        "What were TotalEnergies Scope 1 and 2 emissions in 2024?", CORPUS
    )
    assert plan.company == "TotalEnergies"
    assert plan.intent == "esg"
    assert "scope1_2_emissions" in plan.metrics
    assert "esg_report" in plan.doc_types


def test_planner_contradiction_intent():
    plan = heuristic_plan(
        "Do LVMH reports conflict on revenue for FY2023?", CORPUS
    )
    assert plan.intent == "contradiction"


def test_planner_flags_out_of_scope_company():
    plan = heuristic_plan("What is Apple's revenue in 2024?", CORPUS)
    assert plan.out_of_scope
    assert plan.company is None


def test_planner_resolves_last_three_years():
    plan = heuristic_plan("Show LVMH revenue over the last three years.", CORPUS)
    assert plan.periods == [2022, 2023, 2024]


def test_meta_question_is_not_out_of_scope():
    plan = heuristic_plan("Which company reports a high5+ environmental programme?", CORPUS)
    assert plan.out_of_scope is False
    assert plan.company is None


def test_pipeline_question_stays_qualitative():
    plan = heuristic_plan(
        "What does Sanofi say about its research and development pipeline in 2024?",
        CORPUS,
    )
    assert plan.intent == "qualitative"
    assert plan.needs_financial is False


def test_llm_cannot_mark_a_qualitative_question_as_financial():
    """The Opella disposal question is qualitative; a ``needs_financial`` flag
    from the planner LLM must not send it down the financial refusal path."""
    llm = _StubPlanLLM(
        {
            "intent": "qualitative",
            "company": "Sanofi",
            "metrics": [],
            "periods": [],
            "needs_financial": True,
            "needs_tables": True,
            "out_of_scope": False,
            "search_query": "Sanofi Opella disposal",
            "sub_questions": [],
            "reasoning": "stub",
        }
    )
    plan, used_llm = plan_research(
        "What does Sanofi say about the Opella disposal?", SANOFI_CORPUS, llm
    )
    assert used_llm is True
    assert plan.intent == "qualitative"
    assert plan.needs_financial is False


def test_llm_financial_question_keeps_financial_requirement():
    llm = _StubPlanLLM(
        {
            "intent": "financial_comparison",
            "company": "Sanofi",
            "metrics": ["revenue"],
            "periods": [2023, 2024],
            "needs_financial": True,
            "needs_tables": True,
            "out_of_scope": False,
            "search_query": "Sanofi net sales 2023 2024",
            "sub_questions": [],
            "reasoning": "stub",
        }
    )
    plan, used_llm = plan_research(
        "Compare Sanofi's net sales in FY2023 and FY2024.", SANOFI_CORPUS, llm
    )
    assert used_llm is True
    assert plan.intent == "financial_comparison"
    assert plan.needs_financial is True


def test_emissions_specificity():
    plan = heuristic_plan("Compare Sanofi Scope 1 and 2 emissions in 2024.", CORPUS)
    assert plan.metrics == ["scope1_2_emissions"]
    scope3 = heuristic_plan("What were Sanofi's Scope 3 GHG emissions in 2024?", CORPUS)
    assert scope3.metrics == ["scope3_emissions"]
