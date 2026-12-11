import { useEffect, useState } from "react";
import { api, roleLabel } from "./api";
import type { DemoUser, Facets, ResearchQuery, User } from "./types";
import { ResearchView } from "./components/ResearchView";
import { DocumentsView } from "./components/DocumentsView";
import { HistoryView } from "./components/HistoryView";
import { EvaluationView } from "./components/EvaluationView";

type Tab = "research" | "documents" | "history" | "evaluation";

const STORAGE_KEY = "ira_api_key";

const NAV: { id: Tab; label: string; hint: string }[] = [
  { id: "research", label: "Research", hint: "Ask the corpus" },
  { id: "documents", label: "Documents", hint: "Library & RBAC" },
  { id: "history", label: "History", hint: "Audit trail" },
  { id: "evaluation", label: "Evaluation", hint: "Quality metrics" },
];

function Login({
  onLogin,
  error,
  checking,
}: {
  onLogin: (key: string) => void;
  error: string | null;
  checking: boolean;
}) {
  const [key, setKey] = useState("");
  const [demoUsers, setDemoUsers] = useState<DemoUser[]>([]);
  const [demoError, setDemoError] = useState(false);

  useEffect(() => {
    api
      .demoUsers()
      .then((result) => setDemoUsers(result.users))
      .catch(() => setDemoError(true));
  }, []);

  return (
    <div className="login-shell">
      <div className="login-visual">
        <div className="login-brand">
          <span className="brand-mark">V</span>
          <span>Verity</span>
        </div>
        <h1>Evidence, not vibes.</h1>
        <p>
          A multi-agent research desk that reads annual reports, ESG disclosures and investor
          presentations — then shows you the page behind every number.
        </p>
        <div className="login-points">
          <div>
            <strong>01</strong>
            <span>Hybrid retrieval over page-level evidence</span>
          </div>
          <div>
            <strong>02</strong>
            <span>Claim verification and contradiction detection</span>
          </div>
          <div>
            <strong>03</strong>
            <span>Role-based access enforced in SQL</span>
          </div>
        </div>
        <p className="login-disclaimer">Research tool. Not investment advice.</p>
      </div>

      <div className="login-panel">
        <span className="eyebrow">Sign in</span>
        <h2>Open the research room</h2>
        <p className="muted">
          Use one of the seeded demo identities to experience the permission model.
        </p>

        {demoUsers.length > 0 ? (
          <div className="demo-users">
            {demoUsers.map((user) => (
              <button
                key={user.role}
                className="demo-user"
                onClick={() => onLogin(user.api_key)}
                disabled={checking}
              >
                <span className="demo-avatar">
                  {user.label
                    .split(" ")
                    .map((part) => part[0])
                    .join("")}
                </span>
                <span>
                  <strong>{user.label}</strong>
                  <span className="muted tiny">{roleLabel(user.role)}</span>
                </span>
                <span className="demo-arrow">→</span>
              </button>
            ))}
          </div>
        ) : (
          <p className="muted tiny">
            {demoError
              ? "Demo identities are unavailable. Paste a seeded API key below."
              : "Loading demo identities…"}
          </p>
        )}

        <div className="divider">
          <span>or paste an API key</span>
        </div>
        <div className="manual-key">
          <input
            type="password"
            value={key}
            onChange={(event) => setKey(event.target.value)}
            placeholder="X-API-Key"
            onKeyDown={(event) => {
              if (event.key === "Enter" && key) onLogin(key);
            }}
          />
          <button className="button primary" onClick={() => key && onLogin(key)} disabled={checking}>
            {checking ? "Checking…" : "Enter"}
          </button>
        </div>
        {error && <p className="error-text">{error}</p>}
        <p className="tiny muted login-hint">
          Demo mode only. Credentials are seeded from local environment variables; nothing is sent
          anywhere except the local API.
        </p>
      </div>
    </div>
  );
}

export default function App() {
  const [apiKey, setApiKey] = useState<string>(() => localStorage.getItem(STORAGE_KEY) || "");
  const [user, setUser] = useState<User | null>(null);
  const [checking, setChecking] = useState(false);
  const [authError, setAuthError] = useState<string | null>(null);
  const [tab, setTab] = useState<Tab>("research");
  const [facets, setFacets] = useState<Facets | null>(null);
  const [historyRefresh, setHistoryRefresh] = useState(0);
  const [loadedQuery, setLoadedQuery] = useState<ResearchQuery | null>(null);

  useEffect(() => {
    if (!apiKey) return;
    let active = true;
    setChecking(true);
    api
      .me(apiKey)
      .then((result) => {
        if (active) {
          setUser(result);
          setAuthError(null);
        }
      })
      .catch((err: Error) => {
        if (active) {
          setAuthError(err.message);
          setUser(null);
        }
      })
      .finally(() => {
        if (active) setChecking(false);
      });
    return () => {
      active = false;
    };
  }, [apiKey]);

  useEffect(() => {
    if (!user) return;
    api
      .facets(apiKey)
      .then(setFacets)
      .catch(() => setFacets(null));
  }, [apiKey, user]);

  function signIn(candidate: string) {
    setAuthError(null);
    setChecking(true);
    api
      .me(candidate)
      .then((result) => {
        setUser(result);
        setApiKey(candidate);
        localStorage.setItem(STORAGE_KEY, candidate);
      })
      .catch((err: Error) => setAuthError(err.message))
      .finally(() => setChecking(false));
  }

  function signOut() {
    setUser(null);
    setApiKey("");
    setFacets(null);
    setLoadedQuery(null);
    localStorage.removeItem(STORAGE_KEY);
  }

  if (!user) {
    return <Login onLogin={signIn} error={authError} checking={checking} />;
  }

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <span className="brand-mark">V</span>
          <div>
            <strong>Verity</strong>
            <span className="tiny muted">Investment research</span>
          </div>
        </div>

        <nav className="nav">
          {NAV.filter((item) => item.id !== "evaluation" || user.role === "administrator").map(
            (item) => (
              <button
                key={item.id}
                className={`nav-item ${tab === item.id ? "active" : ""}`}
                onClick={() => setTab(item.id)}
              >
                <span className="nav-glyph">{item.label[0]}</span>
                <span>
                  <strong>{item.label}</strong>
                  <span className="tiny muted">{item.hint}</span>
                </span>
              </button>
            ),
          )}
        </nav>

        <div className="sidebar-card">
          <span className="eyebrow">Current identity</span>
          <strong>{user.name}</strong>
          <span className="role-badge">{roleLabel(user.role)}</span>
          <p className="tiny muted">
            Retrieval is scoped to this role before evidence reaches the agents.
          </p>
          <button className="text-button" onClick={signOut}>
            Switch identity
          </button>
        </div>

        <div className="sidebar-foot">
          <span>Evidence-first</span>
          <span>·</span>
          <span>Not investment advice</span>
        </div>
      </aside>

      <main className="main">
        <header className="topbar">
          <div className="breadcrumb">
            <span>Workspace</span>
            <span className="sep">/</span>
            <strong>{NAV.find((item) => item.id === tab)?.label}</strong>
          </div>
          <div className="topbar-right">
            <span className="status-dot" />
            <span className="tiny muted">{api.baseUrl.replace(/^https?:\/\//, "")}</span>
            <span className="user-chip">{user.name.split(" ")[0]}</span>
          </div>
        </header>

        <div className="main-scroll">
          {tab === "research" && (
            <ResearchView
              user={user}
              apiKey={apiKey}
              facets={facets}
              loadedQuery={loadedQuery}
              onQueryComplete={() => setHistoryRefresh((value) => value + 1)}
            />
          )}
          {tab === "documents" && (
            <DocumentsView
              user={user}
              apiKey={apiKey}
              facets={facets}
              onFacetsChanged={() => {
                api.facets(apiKey).then(setFacets).catch(() => undefined);
              }}
            />
          )}
          {tab === "history" && (
            <HistoryView
              key={historyRefresh}
              apiKey={apiKey}
              onOpen={(query) => {
                setLoadedQuery(query);
                setTab("research");
              }}
            />
          )}
          {tab === "evaluation" && <EvaluationView user={user} apiKey={apiKey} />}
        </div>
      </main>
    </div>
  );
}
