import { useEffect, useState } from "react";
import { api, formatNumber, roleLabel } from "../api";
import type { DocumentRecord, Facets, User } from "../types";

const ALL_ROLES = ["equity_analyst", "esg_analyst", "credit_analyst", "administrator"];

function statusBadge(status: string) {
  const cls =
    status === "ready"
      ? "badge badge-ok"
      : status === "failed"
        ? "badge badge-bad"
        : "badge badge-warn";
  return <span className={cls}>{status}</span>;
}

function DocumentModal({
  apiKey,
  document,
  onClose,
}: {
  apiKey: string;
  document: DocumentRecord;
  onClose: () => void;
}) {
  const [page, setPage] = useState("Loading page 1…");
  useEffect(() => {
    api
      .page(apiKey, document.id, 1)
      .then((result) => setPage(result.text || "(No extractable text on page 1.)"))
      .catch((err: Error) => setPage(`Unable to load page: ${err.message}`));
  }, [apiKey, document.id]);

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal doc-modal" onClick={(event) => event.stopPropagation()}>
        <div className="modal-head">
          <div>
            <span className="eyebrow">Document record</span>
            <h3>{document.title}</h3>
            <p className="muted">
              {document.company} · FY{document.fiscal_year} · {document.doc_type.replaceAll("_", " ")}
            </p>
          </div>
          <button className="icon-button" onClick={onClose} aria-label="Close">
            ✕
          </button>
        </div>
        <div className="doc-facts">
          <div>
            <span className="eyebrow">Pages</span>
            <strong>{formatNumber(document.page_count, 0)}</strong>
          </div>
          <div>
            <span className="eyebrow">Chunks</span>
            <strong>{formatNumber(document.chunk_count ?? 0, 0)}</strong>
          </div>
          <div>
            <span className="eyebrow">Tables</span>
            <strong>{formatNumber(document.table_count ?? 0, 0)}</strong>
          </div>
          <div>
            <span className="eyebrow">Language</span>
            <strong>{document.language.toUpperCase()}</strong>
          </div>
        </div>
        <div className="role-row">
          {document.allowed_roles.map((role) => (
            <span className="role-chip" key={role}>
              {roleLabel(role)}
            </span>
          ))}
        </div>
        <div className="page-preview">
          <span className="eyebrow">Page 1 preview</span>
          <pre>{page}</pre>
        </div>
        <div className="modal-actions">
          {document.source_url && (
            <a className="button ghost" href={document.source_url} target="_blank" rel="noreferrer">
              Public source ↗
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

export function DocumentsView({
  user,
  apiKey,
  facets,
  onFacetsChanged,
}: {
  user: User;
  apiKey: string;
  facets: Facets | null;
  onFacetsChanged: () => void;
}) {
  const [documents, setDocuments] = useState<DocumentRecord[]>([]);
  const [company, setCompany] = useState("");
  const [docType, setDocType] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [selected, setSelected] = useState<DocumentRecord | null>(null);
  const [uploadOpen, setUploadOpen] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [uploadMessage, setUploadMessage] = useState<string | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [title, setTitle] = useState("");
  const [uploadCompany, setUploadCompany] = useState("");
  const [uploadType, setUploadType] = useState("annual_report");
  const [uploadYear, setUploadYear] = useState("2024");
  const [allowedRoles, setAllowedRoles] = useState<string[]>(ALL_ROLES);

  async function load() {
    setLoading(true);
    setError(null);
    try {
      const result = await api.documents(apiKey, { company, doc_type: docType });
      setDocuments(result.items);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not load documents.");
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    load();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [apiKey, company, docType]);

  const isAdmin = user.role === "administrator";

  async function upload() {
    if (!file || !title || !uploadCompany) {
      setUploadMessage("File, title and company are required.");
      return;
    }
    setUploading(true);
    setUploadMessage("Uploading and parsing the PDF…");
    try {
      const form = new FormData();
      form.append("file", file);
      form.append("title", title);
      form.append("company", uploadCompany);
      form.append("doc_type", uploadType);
      form.append("fiscal_year", uploadYear);
      form.append("allowed_roles", allowedRoles.join(","));
      const result = await api.upload(apiKey, form);
      setUploadMessage(result.message);
      let document = result.document;
      for (let attempt = 0; attempt < 80 && ["pending", "processing"].includes(document.status); attempt += 1) {
        await new Promise((resolve) => setTimeout(resolve, 1500));
        document = await api.document(apiKey, document.id);
        setUploadMessage(
          document.status === "ready"
            ? "Document indexed and ready."
            : document.status === "failed"
              ? `Parsing failed: ${document.error}`
              : `Indexing… (${document.status})`,
        );
      }
      if (document.status === "ready") {
        setFile(null);
        setTitle("");
        setUploadMessage("Document indexed and ready.");
        await load();
        onFacetsChanged();
      }
    } catch (err) {
      setUploadMessage(err instanceof Error ? err.message : "Upload failed.");
    } finally {
      setUploading(false);
    }
  }

  return (
    <div className="view">
      <div className="view-head">
        <div>
          <span className="eyebrow">Library</span>
          <h1>Document corpus</h1>
          <p className="lede">
            Public CAC40 reports with page-level indexing, extracted tables and role-based access
            metadata. Restricted documents are invisible to unauthorized roles at query time.
          </p>
        </div>
        {isAdmin && (
          <button className="button primary" onClick={() => setUploadOpen((value) => !value)}>
            {uploadOpen ? "Close upload" : "+ Upload PDF"}
          </button>
        )}
      </div>

      {isAdmin && uploadOpen && (
        <section className="card upload-card">
          <div className="section-label">
            <span className="eyebrow">Ingest a document</span>
            <span className="muted tiny">PDF · text + tables + embeddings + RBAC metadata</span>
          </div>
          <div className="upload-grid">
            <label>
              <span>PDF file</span>
              <input
                type="file"
                accept="application/pdf"
                onChange={(event) => setFile(event.target.files?.[0] || null)}
              />
            </label>
            <label>
              <span>Title</span>
              <input value={title} onChange={(event) => setTitle(event.target.value)} placeholder="Sanofi Annual Report 2024" />
            </label>
            <label>
              <span>Company</span>
              <input value={uploadCompany} onChange={(event) => setUploadCompany(event.target.value)} placeholder="Sanofi" />
            </label>
            <label>
              <span>Type</span>
              <select value={uploadType} onChange={(event) => setUploadType(event.target.value)}>
                <option value="annual_report">Annual report</option>
                <option value="esg_report">ESG report</option>
                <option value="presentation">Presentation</option>
                <option value="other">Other</option>
              </select>
            </label>
            <label>
              <span>Fiscal year</span>
              <input value={uploadYear} onChange={(event) => setUploadYear(event.target.value)} inputMode="numeric" />
            </label>
          </div>
          <div className="role-picker">
            <span className="eyebrow">Allowed roles</span>
            {ALL_ROLES.map((role) => (
              <label className="check" key={role}>
                <input
                  type="checkbox"
                  checked={allowedRoles.includes(role)}
                  onChange={(event) =>
                    setAllowedRoles((current) =>
                      event.target.checked ? [...current, role] : current.filter((r) => r !== role),
                    )
                  }
                />
                {roleLabel(role)}
              </label>
            ))}
          </div>
          <div className="upload-actions">
            <button className="button primary" onClick={upload} disabled={uploading}>
              {uploading ? "Indexing…" : "Upload and index"}
            </button>
            {uploadMessage && <span className="muted tiny">{uploadMessage}</span>}
          </div>
        </section>
      )}

      <section className="card table-card">
        <div className="table-toolbar">
          <div className="filters">
            <select value={company} onChange={(event) => setCompany(event.target.value)}>
              <option value="">All companies</option>
              {facets?.companies.map((item) => (
                <option key={item.company} value={item.company}>
                  {item.company}
                </option>
              ))}
            </select>
            <select value={docType} onChange={(event) => setDocType(event.target.value)}>
              <option value="">All document types</option>
              <option value="annual_report">Annual report</option>
              <option value="esg_report">ESG report</option>
              <option value="presentation">Presentation</option>
            </select>
          </div>
          <span className="muted tiny">{loading ? "Loading…" : `${documents.length} visible documents`}</span>
        </div>
        {error && <p className="error-text">{error}</p>}
        <div className="table-wrap">
          <table className="data-table doc-table">
            <thead>
              <tr>
                <th>Document</th>
                <th>Company</th>
                <th>Period</th>
                <th>Type</th>
                <th className="numeric">Pages</th>
                <th>Status</th>
                <th>Access</th>
              </tr>
            </thead>
            <tbody>
              {documents.map((document) => (
                <tr key={document.id} onClick={() => setSelected(document)}>
                  <td>
                    <strong>{document.title}</strong>
                    <span className="muted tiny">{document.source_url ? "public source" : "local upload"}</span>
                  </td>
                  <td>{document.company}</td>
                  <td>FY{document.fiscal_year}</td>
                  <td>{document.doc_type.replaceAll("_", " ")}</td>
                  <td className="numeric mono">{formatNumber(document.page_count, 0)}</td>
                  <td>{statusBadge(document.status)}</td>
                  <td>
                    <div className="role-dots">
                      {document.allowed_roles.map((role) => (
                        <span className="role-dot" key={role} title={roleLabel(role)}>
                          {roleLabel(role)
                            .split(" ")
                            .map((word) => word[0])
                            .join("")}
                        </span>
                      ))}
                    </div>
                  </td>
                </tr>
              ))}
              {!documents.length && !loading && (
                <tr>
                  <td colSpan={7} className="empty-cell">
                    No documents match these filters for your role.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </section>

      <div className="info-strip">
        <span className="eyebrow">RBAC demo</span>
        <p>
          BNP Paribas' FY2024 report is restricted to <strong>Credit Analyst</strong> and{" "}
          <strong>Administrator</strong>. Sign in as an equity analyst: the document disappears from
          this list and retrieval returns a permission denial.
        </p>
      </div>

      {selected && (
        <DocumentModal apiKey={apiKey} document={selected} onClose={() => setSelected(null)} />
      )}
    </div>
  );
}
