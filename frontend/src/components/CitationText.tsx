import type { Citation } from "../types";

export function CitationText({
  text,
  citations,
  onCitation,
}: {
  text: string;
  citations: Map<string, Citation>;
  onCitation: (citation: Citation) => void;
}) {
  const parts = text.split(/(\[E\d+\])/g);
  return (
    <>
      {parts.map((part, index) => {
        const match = part.match(/^\[(E\d+)\]$/);
        if (!match) return <span key={index}>{part}</span>;
        const id = match[1];
        const citation = citations.get(id);
        return (
          <button
            key={index}
            className={`citation-chip ${citation ? "" : "citation-missing"}`}
            title={citation ? `${citation.document_title}, p.${citation.page_number}` : id}
            onClick={() => citation && onCitation(citation)}
            disabled={!citation}
          >
            {id}
          </button>
        );
      })}
    </>
  );
}
