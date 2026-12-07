import { useEffect, useState } from "react";
import { Copy, GitMerge, Layers, Tag } from "lucide-react";
import { api } from "../api/client";
import type {
  ClassificationResponse,
  ClusteringResponse,
  DocumentItem,
  DuplicateResponse,
  SimilarDocument,
} from "../types";

export function NlpWorkbench() {
  const [docs, setDocs] = useState<DocumentItem[]>([]);
  const [selectedDocId, setSelectedDocId] = useState("");
  const [similar, setSimilar] = useState<SimilarDocument[]>([]);
  const [duplicates, setDuplicates] = useState<DuplicateResponse | null>(null);
  const [clusters, setClusters] = useState<ClusteringResponse | null>(null);
  const [classifyText, setClassifyText] = useState("");
  const [classification, setClassification] = useState<ClassificationResponse | null>(null);
  const [threshold, setThreshold] = useState(0.92);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState<string | null>(null);

  useEffect(() => {
    api
      .listDocuments()
      .then((items) => {
        setDocs(items);
        if (items.length > 0) setSelectedDocId(items[0].id);
      })
      .catch((err) => setError(err instanceof Error ? err.message : "Failed to load docs"));
  }, []);

  const runSimilar = async () => {
    if (!selectedDocId) return;
    setBusy("similar");
    setError(null);
    try {
      setSimilar(await api.similarDocuments(selectedDocId, 5));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Similarity check failed");
    } finally {
      setBusy(null);
    }
  };

  const runDuplicates = async () => {
    setBusy("duplicates");
    setError(null);
    try {
      setDuplicates(await api.detectDuplicates(threshold));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Duplicate detection failed");
    } finally {
      setBusy(null);
    }
  };

  const runCluster = async () => {
    setBusy("cluster");
    setError(null);
    try {
      setClusters(await api.clusterDocuments(2));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Clustering failed");
    } finally {
      setBusy(null);
    }
  };

  const runClassify = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy("classify");
    setError(null);
    try {
      if (classifyText.trim()) {
        setClassification(await api.classify({ text: classifyText.trim() }));
      } else if (selectedDocId) {
        setClassification(await api.classify({ document_id: selectedDocId, update_document: true }));
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Classification failed");
    } finally {
      setBusy(null);
    }
  };

  return (
    <div>
      {error && <div className="error-box">{error}</div>}

      <div className="grid-2">
        <div className="card">
          <h3>
            <GitMerge size={16} /> Find Similar Documents
          </h3>
          <div className="row" style={{ marginBottom: "10px" }}>
            <select
              className="select"
              value={selectedDocId}
              onChange={(e) => setSelectedDocId(e.target.value)}
            >
              {docs.length === 0 && <option value="">No documents available</option>}
              {docs.map((d) => (
                <option key={d.id} value={d.id}>
                  {d.filename} ({d.category || "Uncategorized"})
                </option>
              ))}
            </select>
            <button className="btn" onClick={runSimilar} disabled={!selectedDocId || busy === "similar"}>
              {busy === "similar" ? "Finding..." : "Find Similar"}
            </button>
          </div>
          {similar.map((s) => (
            <div key={s.document_id} className="metric-tile" style={{ marginBottom: "8px" }}>
              <div className="row" style={{ justifyContent: "space-between" }}>
                <strong>{s.filename}</strong>
                <span className="badge badge-ok">{(s.similarity * 100).toFixed(1)}%</span>
              </div>
              <div style={{ fontSize: "0.8rem", color: "#64748b" }}>
                {s.category || "Uncategorized"} {s.author ? `• ${s.author}` : ""}
              </div>
            </div>
          ))}
        </div>

        <div className="card">
          <h3>
            <Copy size={16} /> Duplicate Detection
          </h3>
          <div className="row" style={{ marginBottom: "10px" }}>
            <label style={{ fontSize: "0.85rem" }}>
              Similarity threshold:
              <input
                type="number"
                step="0.02"
                min="0.5"
                max="1.0"
                value={threshold}
                onChange={(e) => setThreshold(Number(e.target.value))}
                className="input"
                style={{ width: "85px", marginLeft: "6px" }}
              />
            </label>
            <button className="btn" onClick={runDuplicates} disabled={busy === "duplicates"}>
              {busy === "duplicates" ? "Scanning..." : "Detect Duplicates"}
            </button>
          </div>
          {duplicates && (
            <div style={{ fontSize: "0.88rem" }}>
              <p>
                Exact duplicates: <strong>{duplicates.exact_duplicates.length}</strong> | Near
                duplicates: <strong>{duplicates.near_duplicates.length}</strong>
              </p>
              {[...duplicates.exact_duplicates, ...duplicates.near_duplicates].map((p, idx) => (
                <div key={idx} className="metric-tile" style={{ marginBottom: "6px" }}>
                  <strong>{p.doc_a_filename}</strong> ↔ <strong>{p.doc_b_filename}</strong>{" "}
                  <span className="badge">{p.duplicate_type}</span> ({p.similarity.toFixed(3)})
                </div>
              ))}
            </div>
          )}
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <h3>
            <Layers size={16} /> HDBSCAN Document Clustering
          </h3>
          <button className="btn" onClick={runCluster} disabled={busy === "cluster"}>
            {busy === "cluster" ? "Clustering..." : "Cluster Knowledge Base"}
          </button>
          {clusters && (
            <div style={{ marginTop: "12px", display: "grid", gap: "8px" }}>
              <div style={{ fontSize: "0.85rem", color: "#64748b" }}>
                Total indexed: {clusters.total_documents} | Clusters: {clusters.clusters.length} |
                Noise: {clusters.noise_documents.length}
              </div>
              {clusters.clusters.map((c) => (
                <div key={c.cluster_id} className="metric-tile">
                  <strong>
                    Cluster #{c.cluster_id}: {c.label}
                  </strong>
                  <div style={{ fontSize: "0.8rem", color: "#64748b", margin: "4px 0" }}>
                    Keywords: {c.keywords.join(", ") || "—"}
                  </div>
                  <div style={{ fontSize: "0.84rem" }}>
                    {c.documents.map((d) => d.filename).join(", ")}
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="card">
          <h3>
            <Tag size={16} /> Zero-Shot Classification
          </h3>
          <form onSubmit={runClassify} style={{ display: "grid", gap: "10px" }}>
            <textarea
              className="textarea"
              rows={3}
              placeholder="Paste text to classify (or leave blank to classify the selected document above)..."
              value={classifyText}
              onChange={(e) => setClassifyText(e.target.value)}
            />
            <button className="btn" type="submit" disabled={busy === "classify"}>
              {busy === "classify" ? "Classifying..." : "Classify"}
            </button>
          </form>
          {classification && (
            <div className="metric-tile" style={{ marginTop: "10px" }}>
              <div className="row" style={{ justifyContent: "space-between" }}>
                <strong>{classification.predicted_category}</strong>
                <span className="badge badge-ok">
                  {(classification.confidence * 100).toFixed(1)}% confidence
                </span>
              </div>
              <div style={{ marginTop: "8px", fontSize: "0.82rem", color: "#475569" }}>
                {classification.scores.slice(0, 4).map((s) => (
                  <div key={s.category}>
                    {s.category}: {(s.score * 100).toFixed(1)}%
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
