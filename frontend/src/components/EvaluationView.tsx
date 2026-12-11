import { useEffect, useRef, useState } from "react";
import { api, formatNumber } from "../api";
import type { EvalReport, EvalRun, User } from "../types";

const METRIC_LABELS: Record<string, string> = {
  pass_rate: "Pass rate",
  recall_at_k: "Recall@K",
  precision_at_k: "Precision@K",
  answer_accuracy: "Answer accuracy",
  faithfulness: "Faithfulness",
  citation_correctness: "Citation correctness",
  unsupported_claims: "Unsupported claims",
  routing_accuracy: "Routing accuracy",
  tool_selection_accuracy: "Tool selection",
  missing_info_handling: "Missing info handling",
  contradiction_detection: "Contradiction detection",
  permission_enforcement: "Permission enforcement",
};

function pct(value: number | undefined): string {
  if (value === undefined) return "—";
  return `${(value * 100).toFixed(1)}%`;
}

export function EvaluationView({ user, apiKey }: { user: User; apiKey: string }) {
  const [runs, setRuns] = useState<EvalRun[]>([]);
  const [active, setActive] = useState<EvalReport | null>(null);
  const [limit, setLimit] = useState("30");
  const [judge, setJudge] = useState(false);
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [pollingId, setPollingId] = useState<string | null>(null);
  const timer = useRef<number | null>(null);

  const isAdmin = user.role === "administrator";

  async function loadRuns() {
    if (!isAdmin) return;
    try {
      const result = await api.evaluationRuns(apiKey);
      setRuns(result.items);
      if (!active && result.items.length) {
        const latest = result.items[0];
        if (latest.status === "completed") {
          const report = await api.evaluationRun(apiKey, latest.id);
          setActive(report);
        }
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not load evaluation runs.");
    }
  }

  useEffect(() => {
    loadRuns();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [apiKey, isAdmin]);

  useEffect(() => {
    if (!pollingId) return;
    async function poll() {
      try {
        const report = await api.evaluationRun(apiKey, pollingId!);
        setActive(report);
        if (report.status === "completed" || report.status === "failed") {
          setPollingId(null);
          setStarting(false);
          loadRuns();
        }
      } catch (err) {
        setError(err instanceof Error ? err.message : "Could not fetch evaluation run.");
        setPollingId(null);
        setStarting(false);
      }
    }
    poll();
    timer.current = window.setInterval(poll, 2500);
    return () => {
      if (timer.current) window.clearInterval(timer.current);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pollingId, apiKey]);

  async function start() {
    setError(null);
    setStarting(true);
    try {
      const parsedLimit = limit.trim() ? Number(limit) : null;
      const run = await api.startEvaluation(apiKey, parsedLimit, judge);
      setPollingId(run.id);
      setActive(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not start evaluation.");
      setStarting(false);
    }
  }

  if (!isAdmin) {
    return (
      <div className="view">
        <div className="view-head">
          <div>
            <span className="eyebrow">Evaluation</span>
            <h1>Restricted</h1>
            <p className="lede">Evaluation runs are available to administrators only.</p>
          </div>
        </div>
      </div>
    );
  }

  const metrics = active?.metrics;
  const running = starting || pollingId !== null;

  return (
    <div className="view">
      <div className="view-head">
        <div>
          <span className="eyebrow">Quality gate</span>
          <h1>Evaluation</h1>
          <p className="lede">
            Reproducible benchmark of retrieval, answer quality, agent routing, missing-evidence
            handling and permission enforcement. Reports are also written to <code>reports/</code>.
          </p>
        </div>
      </div>

      <section className="card eval-controls">
        <label>
          <span>Question limit</span>
          <input value={limit} onChange={(event) => setLimit(event.target.value)} inputMode="numeric" />
        </label>
        <label className="check">
          <input type="checkbox" checked={judge} onChange={(event) => setJudge(event.target.checked)} />
          LLM-as-judge (slower)
        </label>
        <button className="button primary" onClick={start} disabled={running}>
          {running ? "Running evaluation…" : "Run evaluation"}
        </button>
        {running && <span className="muted tiny">Evaluating questions sequentially; this can take a few minutes.</span>}
      </section>

      {error && <p className="error-text">{error}</p>}

      {metrics && (
        <>
          <div className="metric-grid">
            {Object.entries(METRIC_LABELS).map(([key, label]) => {
              const value = metrics[key as keyof typeof metrics] as number | undefined;
              const isRate = key !== "unsupported_claims";
              return (
                <div className="metric-card" key={key}>
                  <span className="eyebrow">{label}</span>
                  <strong>{isRate ? pct(value) : pct(value)}</strong>
                  <div className="metric-bar">
                    <span style={{ width: `${Math.max(0, Math.min(100, (value || 0) * 100))}%` }} />
                  </div>
                </div>
              );
            })}
          </div>

          <section className="card">
            <div className="section-label">
              <span className="eyebrow">Run detail</span>
              <span className="muted tiny">
                {metrics.passed}/{metrics.total_questions} passed · mean latency{" "}
                {formatNumber(metrics.mean_latency_ms, 0)} ms · model {active?.model}
              </span>
            </div>
            <p className="muted tiny mono">dataset {active?.dataset_hash?.slice(0, 16)} · commit {active?.git_commit?.slice(0, 8)}</p>
            {active?.failure_cases?.length ? (
              <div className="failure-list">
                {active.failure_cases.map((failure) => (
                  <div className="failure-item" key={failure.question_id}>
                    <div className="failure-head">
                      <span className="badge badge-bad">{failure.question_id}</span>
                      <strong>{failure.question}</strong>
                    </div>
                    <ul>
                      {failure.failures.map((item, index) => (
                        <li key={index}>{item}</li>
                      ))}
                    </ul>
                  </div>
                ))}
              </div>
            ) : (
              <p className="muted">No failures in this run.</p>
            )}
          </section>
        </>
      )}

      <section className="card">
        <div className="section-label">
          <span className="eyebrow">Recent runs</span>
          <span className="muted tiny">{runs.length} stored runs</span>
        </div>
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Run</th>
                <th>Status</th>
                <th>Pass rate</th>
                <th>Model</th>
                <th>Started</th>
              </tr>
            </thead>
            <tbody>
              {runs.map((run) => (
                <tr
                  key={run.id}
                  onClick={() =>
                    api
                      .evaluationRun(apiKey, run.id)
                      .then(setActive)
                      .catch((err: Error) => setError(err.message))
                  }
                >
                  <td className="mono tiny">{run.id.slice(0, 8)}</td>
                  <td>
                    <span className={`badge ${run.status === "completed" ? "badge-ok" : run.status === "failed" ? "badge-bad" : "badge-warn"}`}>
                      {run.status}
                    </span>
                  </td>
                  <td>{run.metrics ? pct(run.metrics.pass_rate) : "—"}</td>
                  <td className="mono tiny">{run.model || "—"}</td>
                  <td className="muted tiny">{new Date(run.started_at).toLocaleString()}</td>
                </tr>
              ))}
              {!runs.length && (
                <tr>
                  <td colSpan={5} className="empty-cell">
                    No evaluation runs yet.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
