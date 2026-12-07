import { useEffect, useState } from "react";
import { Search, Trash2, Upload } from "lucide-react";
import { api } from "../api/client";
import type { DocumentItem, SearchHit } from "../types";

export function DocumentsAndSearch() {
  const [docs, setDocs] = useState<DocumentItem[]>([]);
  const [loadingDocs, setLoadingDocs] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Upload state
  const [file, setFile] = useState<File | null>(null);
  const [author, setAuthor] = useState("");
  const [category, setCategory] = useState("");
  const [source, setSource] = useState("");
  const [uploading, setUploading] = useState(false);

  // Search state
  const [query, setQuery] = useState("");
  const [mode, setMode] = useState<"hybrid" | "semantic" | "keyword">("hybrid");
  const [filterAuthor, setFilterAuthor] = useState("");
  const [filterCategory, setFilterCategory] = useState("");
  const [hits, setHits] = useState<SearchHit[]>([]);
  const [searching, setSearching] = useState(false);

  const loadDocs = async () => {
    setLoadingDocs(true);
    setError(null);
    try {
      const items = await api.listDocuments();
      setDocs(items);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load documents");
    } finally {
      setLoadingDocs(false);
    }
  };

  useEffect(() => {
    void loadDocs();
  }, []);

  const handleUpload = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!file) return;
    setUploading(true);
    setError(null);
    try {
      const fd = new FormData();
      fd.append("file", file);
      if (author.trim()) fd.append("author", author.trim());
      if (category.trim()) fd.append("category", category.trim());
      if (source.trim()) fd.append("source", source.trim());
      await api.uploadDocument(fd);
      setFile(null);
      setAuthor("");
      setCategory("");
      setSource("");
      await loadDocs();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Upload failed");
    } finally {
      setUploading(false);
    }
  };

  const handleDelete = async (id: string) => {
    setError(null);
    try {
      await api.deleteDocument(id);
      setDocs((prev) => prev.filter((d) => d.id !== id));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Delete failed");
    }
  };

  const handleSearch = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!query.trim()) return;
    setSearching(true);
    setError(null);
    try {
      const res = await api.search({
        query: query.trim(),
        top_k: 10,
        mode,
        author: filterAuthor.trim() || undefined,
        category: filterCategory.trim() || undefined,
      });
      setHits(res.results);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Search failed");
    } finally {
      setSearching(false);
    }
  };

  return (
    <div>
      {error && <div className="error-box">{error}</div>}

      <div className="grid-2">
        <div className="card">
          <h2>Upload Enterprise Document</h2>
          <form onSubmit={handleUpload} style={{ display: "grid", gap: "10px" }}>
            <input
              type="file"
              accept=".pdf,.docx,.txt,.md,.csv"
              onChange={(e) => setFile(e.target.files?.[0] ?? null)}
            />
            <div className="grid-2">
              <input
                className="input"
                placeholder="Author (optional)"
                value={author}
                onChange={(e) => setAuthor(e.target.value)}
              />
              <input
                className="input"
                placeholder="Category (optional)"
                value={category}
                onChange={(e) => setCategory(e.target.value)}
              />
            </div>
            <input
              className="input"
              placeholder="Source (e.g. confluence, sharepoint, github)"
              value={source}
              onChange={(e) => setSource(e.target.value)}
            />
            <button className="btn" type="submit" disabled={!file || uploading}>
              <Upload size={16} />
              {uploading ? "Indexing..." : "Upload & Index"}
            </button>
          </form>
        </div>

        <div className="card">
          <h2>Semantic & Hybrid Search</h2>
          <form onSubmit={handleSearch} style={{ display: "grid", gap: "10px" }}>
            <input
              className="input"
              placeholder="Search documents by meaning or keywords..."
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
            <div className="grid-2">
              <select
                className="select"
                value={mode}
                onChange={(e) => setMode(e.target.value as "hybrid" | "semantic" | "keyword")}
              >
                <option value="hybrid">Hybrid (Vector + BM25 RRF)</option>
                <option value="semantic">Semantic (Qdrant Vector)</option>
                <option value="keyword">Keyword (BM25)</option>
              </select>
              <input
                className="input"
                placeholder="Filter by author"
                value={filterAuthor}
                onChange={(e) => setFilterAuthor(e.target.value)}
              />
            </div>
            <input
              className="input"
              placeholder="Filter by category"
              value={filterCategory}
              onChange={(e) => setFilterCategory(e.target.value)}
            />
            <button className="btn" type="submit" disabled={searching || !query.trim()}>
              <Search size={16} />
              {searching ? "Searching..." : "Search"}
            </button>
          </form>
        </div>
      </div>

      {hits.length > 0 && (
        <div className="card">
          <h3>Search Results ({hits.length})</h3>
          <div style={{ display: "grid", gap: "10px" }}>
            {hits.map((h) => (
              <div key={h.chunk_id} className="metric-tile">
                <div className="row" style={{ justifyContent: "space-between" }}>
                  <strong>
                    {h.title || h.filename} <span className="badge">chunk #{h.chunk_index}</span>
                  </strong>
                  <span className="badge badge-ok">score: {h.score.toFixed(4)}</span>
                </div>
                <p style={{ margin: "6px 0", fontSize: "0.9rem" }}>{h.text}</p>
                <div className="row" style={{ fontSize: "0.78rem", color: "#64748b" }}>
                  <span>File: {h.filename}</span>
                  {h.author && <span>Author: {h.author}</span>}
                  {h.category && <span>Category: {h.category}</span>}
                  {h.source && <span>Source: {h.source}</span>}
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      <div className="card">
        <div className="row" style={{ justifyContent: "space-between", marginBottom: "10px" }}>
          <h3 style={{ margin: 0 }}>Indexed Documents ({docs.length})</h3>
          <button className="btn btn-secondary" onClick={loadDocs} disabled={loadingDocs}>
            {loadingDocs ? "Refreshing..." : "Refresh"}
          </button>
        </div>
        {docs.length === 0 ? (
          <p style={{ color: "#64748b" }}>No documents indexed yet. Upload a file above to get started.</p>
        ) : (
          <table>
            <thead>
              <tr>
                <th>Filename</th>
                <th>Category</th>
                <th>Author</th>
                <th>Chunks</th>
                <th>Status</th>
                <th></th>
              </tr>
            </thead>
            <tbody>
              {docs.map((d) => (
                <tr key={d.id}>
                  <td>
                    <strong>{d.filename}</strong>
                    <div style={{ fontSize: "0.75rem", color: "#64748b" }}>{d.id}</div>
                  </td>
                  <td>{d.category || "—"}</td>
                  <td>{d.author || "—"}</td>
                  <td>{d.chunk_count}</td>
                  <td>
                    <span className={`badge ${d.status === "indexed" ? "badge-ok" : "badge-warn"}`}>
                      {d.status}
                    </span>
                  </td>
                  <td>
                    <button
                      className="btn btn-danger"
                      style={{ padding: "4px 8px" }}
                      onClick={() => handleDelete(d.id)}
                      title="Delete document"
                    >
                      <Trash2 size={14} />
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
}
