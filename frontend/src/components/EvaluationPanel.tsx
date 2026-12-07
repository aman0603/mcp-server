import { useEffect, useState } from "react";
import { Activity, Play } from "lucide-react";
import { api } from "../api/client";

function fmt(val: unknown): string {
  if (typeof val === "number") {
    return Number.isInteger(val) ? String(val) : val.toFixed(4);
  }
  return val == null ? "—" : String(val);
}

export function EvaluationPanel() {
  const [data, setData] = useState<Record<string, unknown> | null>(null);
  const [loading, setLoading] = useState(false);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadDashboard = async () => {
    setLoading(true);
    setError(null);
    try {
      setData(await api.getDashboard());
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load evaluation dashboard");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void loadDashboard();
  }, []);

  const handleRun = async () => {
    setRunning(true);
    setError(null);
    try {
      await api.runEvaluation(5);
      await loadDashboard();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Benchmark run failed");
    } finally {
      setRunning(false);
    }
  };

  const retrieval = (data?.retrieval as Record<string, unknown>) ?? {};
  const hybrid = ((retrieval.strategies as Record<string, unknown>)?.hybrid as Record<string, unknown>) ?? {};
  const rag = (data?.rag as Record<string, unknown>) ?? {};
  const nlp = (data?.nlp as Record<string, unknown>) ?? {};
  const cls = (nlp.classification as Record<string, unknown>) ?? {};
  const sim = (nlp.similarity as Record<string, unknown>) ?? {};
  const clu = (nlp.clustering as Record<string, unknown>) ?? {};
  const sys = (data?.system as Record<string, unknown>) ?? {};
  const reg = (data?.regressions as unknown[]) ?? [];

  return (
    <div>
      {error && <div className="error-box">{error}</div>}
      <div className="card">
        <div className="row" style={{ justifyContent: "space-between" }}>
          <div>
            <h2 style={{ margin: 0 }}>
              <Activity size={18} /> 4-Level Evaluation Dashboard
            </h2>
            <p className="subtitle">
              Retrieval, NLP, RAG, System Performance, and Regression Monitoring
            </p>
          </div>
          <div className="row">
            <button className="btn btn-secondary" onClick={loadDashboard} disabled={loading}>
              {loading ? "Loading..." : "Refresh"}
            </button>
            <button className="btn" onClick={handleRun} disabled={running}>
              <Play size={16} />
              {running ? "Running Benchmark..." : "Run Evaluation"}
            </button>
          </div>
        </div>
      </div>

      {data?.status === "no_benchmark_run_yet" ? (
        <div className="card">
          <p>No benchmark report saved yet. Click <strong>Run Evaluation</strong> to execute the 4-level suite.</p>
        </div>
      ) : (
        <>
          <div className="card">
            <h3>1. Retrieval Performance (Hybrid RRF)</h3>
            <div className="grid-4">
              <div className="metric-tile">
                <div className="metric-label">Precision@K</div>
                <div className="metric-value">{fmt(hybrid.precision_at_k)}</div>
              </div>
              <div className="metric-tile">
                <div className="metric-label">Recall@K</div>
                <div className="metric-value">{fmt(hybrid.recall_at_k)}</div>
              </div>
              <div className="metric-tile">
                <div className="metric-label">MRR</div>
                <div className="metric-value">{fmt(hybrid.mrr)}</div>
              </div>
              <div className="metric-tile">
                <div className="metric-label">NDCG@K</div>
                <div className="metric-value">{fmt(hybrid.ndcg_at_k)}</div>
              </div>
            </div>
          </div>

          <div className="card">
            <h3>2. RAG Quality</h3>
            <div className="grid-4">
              <div className="metric-tile">
                <div className="metric-label">Faithfulness</div>
                <div className="metric-value">{fmt(rag.faithfulness)}</div>
              </div>
              <div className="metric-tile">
                <div className="metric-label">Answer Relevancy</div>
                <div className="metric-value">{fmt(rag.answer_relevancy)}</div>
              </div>
              <div className="metric-tile">
                <div className="metric-label">Citation Accuracy</div>
                <div className="metric-value">{fmt(rag.citation_accuracy)}</div>
              </div>
              <div className="metric-tile">
                <div className="metric-label">Hallucination Rate</div>
                <div className="metric-value">{fmt(rag.hallucination_rate)}</div>
              </div>
            </div>
          </div>

          <div className="card">
            <h3>3. NLP Performance</h3>
            <div className="grid-4">
              <div className="metric-tile">
                <div className="metric-label">Classification Macro-F1</div>
                <div className="metric-value">{fmt(cls.macro_f1)}</div>
              </div>
              <div className="metric-tile">
                <div className="metric-label">Similarity Spearman</div>
                <div className="metric-value">{fmt(sim.spearman_correlation)}</div>
              </div>
              <div className="metric-tile">
                <div className="metric-label">Clustering ARI</div>
                <div className="metric-value">{fmt(clu.adjusted_rand_index)}</div>
              </div>
              <div className="metric-tile">
                <div className="metric-label">Clustering NMI</div>
                <div className="metric-value">{fmt(clu.normalized_mutual_info)}</div>
              </div>
            </div>
          </div>

          <div className="card">
            <h3>4. System Performance & 5. Regressions</h3>
            <div className="grid-4">
              <div className="metric-tile">
                <div className="metric-label">Tool Success Rate</div>
                <div className="metric-value">{fmt(sys.tool_success_rate)}</div>
              </div>
              <div className="metric-tile">
                <div className="metric-label">p95 Latency (ms)</div>
                <div className="metric-value">{fmt(sys.p95_latency_ms)}</div>
              </div>
              <div className="metric-tile">
                <div className="metric-label">Throughput (RPS)</div>
                <div className="metric-value">{fmt(sys.throughput_rps)}</div>
              </div>
              <div className="metric-tile">
                <div className="metric-label">Regressions Detected</div>
                <div className="metric-value">{reg.length}</div>
              </div>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
