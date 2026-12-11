import { useEffect, useState } from "react";
import { api, formatNumber } from "../api";
import type { ResearchQuery } from "../types";

export function HistoryView({
  apiKey,
  onOpen,
}: {
  apiKey: string;
  onOpen: (query: ResearchQuery) => void;
}) {
  const [items, setItems] = useState<ResearchQuery[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    setLoading(true);
    api
      .history(apiKey, 50)
      .then((result) => {
        if (active) setItems(result.items);
      })
      .catch((err: Error) => {
        if (active) setError(err.message);
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [apiKey]);

  return (
    <div className="view">
      <div className="view-head">
        <div>
          <span className="eyebrow">Audit trail</span>
          <h1>Research history</h1>
          <p className="lede">
            Every question is stored with its structured answer, citations, routing decision and
            tool trace.
          </p>
        </div>
      </div>

      {error && <p className="error-text">{error}</p>}
      {loading && <div className="card muted">Loading research history…</div>}
      {!loading && !items.length && (
        <div className="empty-state">
          <div className="empty-mark">◷</div>
          <h3>No research yet.</h3>
          <p>Run a question in the research view; it will appear here with its full evidence trail.</p>
        </div>
      )}

      <div className="history-list">
        {items.map((item) => (
          <button className="history-item card" key={item.id} onClick={() => onOpen(item)}>
            <div className="history-main">
              <span className={`badge ${item.answer?.refusal ? "badge-warn" : "badge-ok"}`}>
                {item.status}
              </span>
              <strong>{item.question}</strong>
              <span className="muted tiny">
                {new Date(item.created_at).toLocaleString()} · intent {item.intent || "—"} ·{" "}
                {item.latency_ms ? `${formatNumber(item.latency_ms / 1000, 1)}s` : "—"}
              </span>
            </div>
            <span className="history-arrow">→</span>
          </button>
        ))}
      </div>
    </div>
  );
}
