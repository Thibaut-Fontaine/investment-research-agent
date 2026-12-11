import { useEffect, useState } from "react";
import { api, citationMap, formatNumber, formatPercent } from "../api";
import type { Answer, Citation, Fact, ToolCall } from "../types";
import { CitationText } from "./CitationText";

function statusClass(status: string): string {
  if (status === "verified" || status === "calculation") return "badge badge-ok";
  if (status === "partially_supported" || status === "unverified") return "badge badge-warn";
  return "badge badge-bad";
}

function metricLabel(metric: string): string {
  return metric
    .replaceAll("_", " ")
    .replace(/\b\w/g, (letter: string) => letter.toUpperCase())
    .replace("Scope1 2", "Scope 1 & 2")
    .replace("R&D", "R&D");
}

function FactRow({
  fact,
  citations,
  onCitation,
}: {
  fact: Fact;
  citations: Map<string, Citation>;
  onCitation: (citation: Citation) => void;
}) {
  return (
    <li className="fact-row">
      <span className={statusClass(fact.status)}>{fact.status.replaceAll("_", " ")}</span>
      <div className="fact-text">
        <CitationText text={fact.statement} citations={citations} onCitation={onCitation} />
      </div>
    </li>
  );
}

export function CitationModal({
  apiKey,
  citation,
  onClose,
}: {
  apiKey: string;
  citation: Citation;
  onClose: () => void;
}) {
  const [pageText, setPageText] = useState<string>("Loading page…");
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    api
      .page(apiKey, citation.document_id, citation.page_number)
      .then((page) => {
        if (active) setPageText(page.text || "(No extractable text on this page.)");
      })
      .catch((err: Error) => {
        if (active) setError(err.message);
      });
    return () => {
      active = false;
    };
  }, [apiKey, citation.document_id, citation.page_number]);

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal citation-modal" onClick={(event) => event.stopPropagation()}>
        <div className="modal-head">
          <div>
            <span className="eyebrow">{citation.evidence_id} · page-level source</span>
            <h3>{citation.document_title}</h3>
            <p className="muted">
              {citation.company} · FY{citation.fiscal_year} · {citation.doc_type.replaceAll("_", " ")} ·
              page {citation.page_number}
            </p>
          </div>
          <button className="icon-button" onClick={onClose} aria-label="Close">
            ✕
          </button>
        </div>
        <div className="citation-excerpt">
          <span className="eyebrow">Retrieved excerpt</span>
          <p>{citation.excerpt}</p>
        </div>
        <div className="page-preview">
          <span className="eyebrow">Page preview</span>
          {error ? <p className="error-text">{error}</p> : <pre>{pageText}</pre>}
        </div>
        <div className="modal-actions">
          {citation.source_url && (
            <a
              className="button ghost"
              href={`${citation.source_url}#page=${citation.page_number}`}
              target="_blank"
              rel="noreferrer"
            >
              Open original PDF ↗
            </a>
          )}
          <button className="button" onClick={onClose}>
            Close
          </button>
        </div>
      </div>
    </div>
  );
}

function ComparisonBlock({
  comparison,
  citations,
  onCitation,
}: {
  comparison: Answer["comparisons"][number];
  citations: Map<string, Citation>;
  onCitation: (citation: Citation) => void;
}) {
  return (
    <div className="comparison-block">
      <div className="comparison-head">
        <h4>{metricLabel(comparison.metric)}</h4>
        <span className="muted">source values with page-level citations</span>
      </div>
      <div className="table-wrap">
        <table className="data-table">
          <thead>
            <tr>
              <th>Period</th>
              <th className="numeric">Value</th>
              <th>Unit</th>
              <th>Source</th>
            </tr>
          </thead>
          <tbody>
            {comparison.periods.map((period) => (
              <tr key={period.period}>
                <td>FY{period.period}</td>
                <td className="numeric mono">{formatNumber(period.value)}</td>
                <td>
                  {period.currency ? `${period.currency} ` : ""}
                  {period.unit || "—"}
                </td>
                <td>
                  {period.document_id ? (
                    <button
                      className="source-link"
                      onClick={() => {
                        const citation = period.evidence_ids
                          .map((id) => citations.get(id))
                          .find(Boolean);
                        if (citation) onCitation(citation);
                      }}
                    >
                      {period.document_title || "source"} · p.{period.page_number}
                    </button>
                  ) : (
                    <span className="muted">—</span>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {comparison.changes.length > 0 && (
        <div className="change-list">
          {comparison.changes.map((change) => (
            <div className="change-pill" key={`${change.from_period}-${change.to_period}`}>
              <span className="muted">
                FY{change.from_period} → FY{change.to_period}
              </span>
              <strong className={change.direction === "decrease" ? "negative" : "positive"}>
                {change.direction === "increase" ? "▲" : change.direction === "decrease" ? "▼" : "●"}{" "}
                {formatNumber(change.absolute_change)} · {formatPercent(change.percentage_change)}
              </strong>
              <span className="tiny muted">calculated</span>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

function ToolTrace({ tools }: { tools: ToolCall[] }) {
  return (
    <div className="trace-table-wrap">
      <table className="data-table trace-table">
        <thead>
          <tr>
            <th>Tool</th>
            <th>Status</th>
            <th className="numeric">Latency</th>
            <th>Output</th>
          </tr>
        </thead>
        <tbody>
          {tools.map((tool, index) => (
            <tr key={`${tool.tool}-${index}`}>
              <td className="mono">{tool.tool}</td>
              <td>
                <span className={tool.success ? "badge badge-ok" : "badge badge-bad"}>
                  {tool.success ? "ok" : "failed"}
                </span>
              </td>
              <td className="numeric mono">{Math.round(tool.latency_ms)} ms</td>
              <td className="mono tiny">
                {tool.error || JSON.stringify(tool.output_summary)}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function AnswerView({
  answer,
  apiKey,
  latencyMs,
}: {
  answer: Answer;
  apiKey: string;
  latencyMs?: number | null;
}) {
  const [activeCitation, setActiveCitation] = useState<Citation | null>(null);
  const citations = citationMap(answer);
  const evidenceCount = answer.citations.length;

  return (
    <article className="answer">
      <header className="answer-head">
        <div>
          <span className="eyebrow">Research answer</span>
          <h2>{answer.headline}</h2>
          <div className="answer-meta">
            <span className="pill">{answer.routing.intent.replaceAll("_", " ")}</span>
            <span className="pill ghost-pill">{answer.routing.agents_run.length} agents</span>
            <span className="pill ghost-pill">{evidenceCount} cited passages</span>
            {latencyMs && <span className="muted tiny">{(latencyMs / 1000).toFixed(1)}s</span>}
          </div>
        </div>
        <div className="confidence">
          <div className="confidence-number">{Math.round(answer.confidence * 100)}%</div>
          <div className="confidence-bar">
            <span style={{ width: `${Math.round(answer.confidence * 100)}%` }} />
          </div>
          <span className="tiny muted">answer confidence</span>
        </div>
      </header>

      {answer.refusal && (
        <div className="alert alert-warn">
          <strong>Insufficient evidence — no answer generated.</strong>
          <p>
            The assistant did not speculate. The corpus does not contain enough verifiable
            evidence for this question.
          </p>
        </div>
      )}

      <section className="card summary-card">
        <div className="section-label">
          <span className="eyebrow">Structured answer</span>
          <span className="muted tiny">every factual claim is linked to a source</span>
        </div>
        <p className="answer-summary">
          <CitationText text={answer.summary} citations={citations} onCitation={setActiveCitation} />
        </p>
      </section>

      {answer.comparisons.length > 0 && (
        <section className="card">
          <div className="section-label">
            <span className="eyebrow">Financial comparison</span>
            <span className="muted tiny">absolute and percentage variations</span>
          </div>
          {answer.comparisons.map((comparison) => (
            <ComparisonBlock
              key={comparison.metric}
              comparison={comparison}
              citations={citations}
              onCitation={setActiveCitation}
            />
          ))}
        </section>
      )}

      {answer.verified_facts.length > 0 && (
        <section className="card">
          <div className="section-label">
            <span className="eyebrow">Verified claims</span>
            <span className="muted tiny">numbers checked against the cited passage</span>
          </div>
          <ul className="fact-list">
            {answer.verified_facts.map((fact, index) => (
              <FactRow
                key={`${fact.statement}-${index}`}
                fact={fact}
                citations={citations}
                onCitation={setActiveCitation}
              />
            ))}
          </ul>
        </section>
      )}

      {answer.contradictions.length > 0 && (
        <section className="card contradiction-card">
          <div className="section-label">
            <span className="eyebrow">Contradictions detected</span>
            <span className="muted tiny">sources disagree; both are shown</span>
          </div>
          {answer.contradictions.map((contradiction, index) => (
            <div className="contradiction" key={index}>
              <p>{contradiction.description}</p>
              <div className="versus">
                <div>
                  <span className="eyebrow">Source A</span>
                  <strong>
                    {contradiction.source_a.value !== null
                      ? `${formatNumber(contradiction.source_a.value)} ${contradiction.source_a.currency || ""} ${contradiction.source_a.unit || ""}`
                      : "statement"}
                  </strong>
                  <span className="muted tiny">
                    {contradiction.source_a.document_title} · p.{contradiction.source_a.page_number}
                  </span>
                </div>
                <span className="versus-mark">vs</span>
                <div>
                  <span className="eyebrow">Source B</span>
                  <strong>
                    {contradiction.source_b.value !== null
                      ? `${formatNumber(contradiction.source_b.value)} ${contradiction.source_b.currency || ""} ${contradiction.source_b.unit || ""}`
                      : "statement"}
                  </strong>
                  <span className="muted tiny">
                    {contradiction.source_b.document_title} · p.{contradiction.source_b.page_number}
                  </span>
                </div>
              </div>
            </div>
          ))}
        </section>
      )}

      {answer.missing_evidence.length > 0 && (
        <section className="card">
          <div className="section-label">
            <span className="eyebrow">Missing or insufficient evidence</span>
            <span className="muted tiny">explicitly reported, not filled in</span>
          </div>
          <ul className="warning-list">
            {answer.missing_evidence.map((item, index) => (
              <li key={index}>{item}</li>
            ))}
          </ul>
        </section>
      )}

      {answer.interpretations.length > 0 && (
        <section className="card interpretation-card">
          <div className="section-label">
            <span className="eyebrow">Analyst interpretation</span>
            <span className="muted tiny">clearly separated from verified facts</span>
          </div>
          <ul>
            {answer.interpretations.map((item, index) => (
              <li key={index}>{item}</li>
            ))}
          </ul>
        </section>
      )}

      {answer.citations.length > 0 && (
        <section className="card">
          <div className="section-label">
            <span className="eyebrow">Sources</span>
            <span className="muted tiny">click a citation to inspect the page</span>
          </div>
          <div className="citation-grid">
            {answer.citations.map((citation) => (
              <button
                key={citation.evidence_id}
                className="citation-card"
                onClick={() => setActiveCitation(citation)}
              >
                <span className="citation-id">{citation.evidence_id}</span>
                <span className="citation-title">{citation.document_title}</span>
                <span className="muted tiny">
                  {citation.company} · FY{citation.fiscal_year} · p.{citation.page_number}
                </span>
              </button>
            ))}
          </div>
        </section>
      )}

      <details className="card trace-card">
        <summary>
          <span className="eyebrow">Agent trace</span>
          <span className="muted tiny">routing, tool calls and execution details</span>
        </summary>
        <div className="trace-body">
          <div className="agent-flow">
            {answer.routing.agents_run.map((agent, index) => (
              <span className="agent-node" key={agent}>
                {agent}
                {index < answer.routing.agents_run.length - 1 && <em>→</em>}
              </span>
            ))}
          </div>
          <p className="muted tiny">{answer.routing.route_explanation}</p>
          <ToolTrace tools={answer.routing.tool_calls} />
          <p className="tiny muted">
            Model: {answer.model || "n/a"} · This is a research tool, not investment advice.
          </p>
        </div>
      </details>

      {activeCitation && (
        <CitationModal
          apiKey={apiKey}
          citation={activeCitation}
          onClose={() => setActiveCitation(null)}
        />
      )}
    </article>
  );
}
