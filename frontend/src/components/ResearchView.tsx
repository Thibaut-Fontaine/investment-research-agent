import { useEffect, useState } from "react";
import { api } from "../api";
import type { Answer, Facets, ResearchQuery, User } from "../types";
import { AnswerView } from "./AnswerView";

const EXAMPLES = [
  "Compare Sanofi's revenue across FY2022, FY2023 and FY2024.",
  "What were Sanofi's Scope 1 and 2 emissions in FY2024?",
  "Do Sanofi's annual report and sustainability report conflict on emissions?",
  "How did Sanofi's net income change between FY2022 and FY2024?",
  "What did Sanofi say about its workforce in FY2023?",
];

const PIPELINE = ["research", "financial", "verification", "reporting"];

export function ResearchView({
  user,
  apiKey,
  facets,
  loadedQuery,
  onQueryComplete,
}: {
  user: User;
  apiKey: string;
  facets: Facets | null;
  loadedQuery: ResearchQuery | null;
  onQueryComplete: () => void;
}) {
  const [question, setQuestion] = useState("");
  const [company, setCompany] = useState("");
  const [docType, setDocType] = useState("");
  const [answer, setAnswer] = useState<Answer | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [activeQuestion, setActiveQuestion] = useState("");
  const [latency, setLatency] = useState<number | null>(null);

  useEffect(() => {
    if (loadedQuery?.answer) {
      setAnswer(loadedQuery.answer);
      setActiveQuestion(loadedQuery.question);
      setQuestion(loadedQuery.question);
      setLatency(loadedQuery.latency_ms);
      setError(null);
    }
  }, [loadedQuery]);

  async function submit() {
    const trimmed = question.trim();
    if (trimmed.length < 5) {
      setError("Ask a question with at least 5 characters.");
      return;
    }
    setLoading(true);
    setError(null);
    setAnswer(null);
    setActiveQuestion(trimmed);
    try {
      const query = await api.ask(apiKey, trimmed, {
        company: company || null,
        doc_types: docType ? [docType] : [],
      });
      if (query.answer) {
        setAnswer(query.answer);
        setLatency(query.latency_ms);
      } else {
        setError(query.error || "The assistant returned no answer.");
      }
      onQueryComplete();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Research request failed.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="view research-view">
      <div className="view-head">
        <div>
          <span className="eyebrow">Evidence room</span>
          <h1>Ask the documents.</h1>
          <p className="lede">
            Questions are routed through research, financial, verification and reporting agents.
            Every number is traced to a page; contradictions and gaps are reported explicitly.
          </p>
        </div>
        <div className="role-note">
          <span className="eyebrow">Access context</span>
          <strong>{user.name}</strong>
          <span className="muted tiny">
            Retrieval is filtered for the {user.role.replaceAll("_", " ")} role before any passage
            leaves the database.
          </span>
        </div>
      </div>

      <section className="ask-card">
        <textarea
          value={question}
          onChange={(event) => setQuestion(event.target.value)}
          placeholder="e.g. Compare Sanofi's revenue across FY2022, FY2023 and FY2024 and calculate the variations."
          rows={3}
          onKeyDown={(event) => {
            if ((event.metaKey || event.ctrlKey) && event.key === "Enter") submit();
          }}
        />
        <div className="ask-controls">
          <label>
            <span>Company</span>
            <select value={company} onChange={(event) => setCompany(event.target.value)}>
              <option value="">Auto-detect</option>
              {facets?.companies.map((item) => (
                <option key={item.company} value={item.company}>
                  {item.company}
                </option>
              ))}
            </select>
          </label>
          <label>
            <span>Document type</span>
            <select value={docType} onChange={(event) => setDocType(event.target.value)}>
              <option value="">All documents</option>
              <option value="annual_report">Annual report</option>
              <option value="esg_report">ESG report</option>
              <option value="presentation">Presentation</option>
            </select>
          </label>
          <button className="button primary" onClick={submit} disabled={loading}>
            {loading ? "Researching…" : "Run research"}
            <span className="shortcut">⌘↵</span>
          </button>
        </div>
        <div className="examples">
          {EXAMPLES.map((example) => (
            <button
              key={example}
              className="example-chip"
              onClick={() => {
                setQuestion(example);
                setAnswer(null);
              }}
            >
              {example}
            </button>
          ))}
        </div>
      </section>

      {loading && (
        <div className="pipeline card">
          <span className="eyebrow">Workflow</span>
          <div className="pipeline-steps">
            {PIPELINE.map((step, index) => (
              <div className="pipeline-step" key={step} style={{ animationDelay: `${index * 0.2}s` }}>
                <span className="pipeline-dot" />
                {step}
              </div>
            ))}
          </div>
          <p className="muted tiny">
            Retrieving passages, extracting figures, verifying numbers and assembling citations.
          </p>
        </div>
      )}

      {error && (
        <div className="alert alert-bad">
          <strong>Request failed</strong>
          <p>{error}</p>
        </div>
      )}

      {answer && (
        <div className="answer-wrap">
          <div className="asked-question">
            <span className="eyebrow">Question</span>
            <p>{activeQuestion}</p>
          </div>
          <AnswerView answer={answer} apiKey={apiKey} latencyMs={latency} />
        </div>
      )}

      {!answer && !loading && !error && (
        <div className="empty-state">
          <div className="empty-mark">◫</div>
          <h3>Start with a company and a reporting period.</h3>
          <p>
            The corpus contains public CAC40 annual reports, ESG reports and results
            presentations. The assistant refuses to answer when the evidence is not there.
          </p>
          <div className="empty-points">
            <span>Page-level citations</span>
            <span>Cross-document contradictions</span>
            <span>Role-based retrieval</span>
          </div>
        </div>
      )}
    </div>
  );
}
