import { useState } from "react";
import { MessageSquare } from "lucide-react";
import { api } from "../api/client";
import type { RAGResponse } from "../types";

export function RagAssistant() {
  const [query, setQuery] = useState("");
  const [category, setCategory] = useState("");
  const [topK, setTopK] = useState(5);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [response, setResponse] = useState<RAGResponse | null>(null);

  const handleAsk = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!query.trim()) return;
    setLoading(true);
    setError(null);
    try {
      const res = await api.askRag({
        query: query.trim(),
        top_k: topK,
        category: category.trim() || undefined,
      });
      setResponse(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "RAG request failed");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div>
      {error && <div className="error-box">{error}</div>}
      <div className="card">
        <h2>Ask the Knowledge Base (Grounded RAG)</h2>
        <form onSubmit={handleAsk} style={{ display: "grid", gap: "10px" }}>
          <textarea
            className="textarea"
            rows={3}
            placeholder="e.g., What are the encryption and retention requirements for customer PII?"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
          <div className="row">
            <input
              className="input"
              style={{ maxWidth: "240px" }}
              placeholder="Optional category filter"
              value={category}
              onChange={(e) => setCategory(e.target.value)}
            />
            <label style={{ fontSize: "0.85rem", color: "#64748b" }}>
              Top-K:
              <input
                type="number"
                min={1}
                max={20}
                value={topK}
                onChange={(e) => setTopK(Number(e.target.value))}
                className="input"
                style={{ width: "70px", marginLeft: "6px" }}
              />
            </label>
            <button className="btn" type="submit" disabled={loading || !query.trim()}>
              <MessageSquare size={16} />
              {loading ? "Generating..." : "Ask Knowledge Base"}
            </button>
          </div>
        </form>
      </div>

      {response && (
        <div className="card">
          <div className="row" style={{ justifyContent: "space-between", marginBottom: "8px" }}>
            <h3 style={{ margin: 0 }}>Answer</h3>
            <span className="badge">Model: {response.model_used}</span>
          </div>
          <p style={{ fontSize: "1rem", whiteSpace: "pre-wrap" }}>{response.answer}</p>

          <h4>Citations ({response.citations.length})</h4>
          <div style={{ display: "grid", gap: "8px" }}>
            {response.citations.map((c) => (
              <div key={`${c.document_id}-${c.citation_id}`} className="metric-tile">
                <div className="row" style={{ justifyContent: "space-between" }}>
                  <strong>
                    [{c.citation_id}] {c.title || c.filename} (chunk #{c.chunk_index})
                  </strong>
                  <span className="badge badge-ok">score: {c.score.toFixed(4)}</span>
                </div>
                <p style={{ margin: "6px 0 0", fontSize: "0.86rem", color: "#334155" }}>
                  {c.excerpt}
                </p>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
