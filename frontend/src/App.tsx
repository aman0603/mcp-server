import { useEffect, useState } from "react";
import { Activity, Cpu, FileSearch, MessageSquare, Settings as SettingsIcon } from "lucide-react";
import { api, getStoredApiKey, setStoredApiKey } from "./api/client";
import { DocumentsAndSearch } from "./components/DocumentsAndSearch";
import { EvaluationPanel } from "./components/EvaluationPanel";
import { NlpWorkbench } from "./components/NlpWorkbench";
import { RagAssistant } from "./components/RagAssistant";

type Tab = "docs" | "rag" | "nlp" | "eval" | "settings";

export function App() {
  const [tab, setTab] = useState<Tab>("docs");
  const [health, setHealth] = useState<string>("checking...");
  const [apiKey, setApiKey] = useState<string>(getStoredApiKey());
  const [savedNotice, setSavedNotice] = useState(false);

  useEffect(() => {
    api
      .health()
      .then((h) => setHealth(`${h.status} (${h.env})`))
      .catch(() => setHealth("unreachable"));
  }, []);

  const handleSaveKey = (e: React.FormEvent) => {
    e.preventDefault();
    setStoredApiKey(apiKey);
    setSavedNotice(true);
    setTimeout(() => setSavedNotice(false), 2000);
  };

  return (
    <div className="layout">
      <header className="header">
        <div>
          <h1>Enterprise Knowledge Server</h1>
          <p className="subtitle">
            Semantic Retrieval, Document Intelligence, Grounded RAG &amp; MCP Platform
          </p>
        </div>
        <span className={`badge ${health.startsWith("ok") ? "badge-ok" : "badge-warn"}`}>
          Backend: {health}
        </span>
      </header>

      <nav className="nav">
        <button className={`tab-btn ${tab === "docs" ? "active" : ""}`} onClick={() => setTab("docs")}>
          <FileSearch size={16} /> Documents &amp; Search
        </button>
        <button className={`tab-btn ${tab === "rag" ? "active" : ""}`} onClick={() => setTab("rag")}>
          <MessageSquare size={16} /> RAG Q&amp;A
        </button>
        <button className={`tab-btn ${tab === "nlp" ? "active" : ""}`} onClick={() => setTab("nlp")}>
          <Cpu size={16} /> Document Intelligence
        </button>
        <button className={`tab-btn ${tab === "eval" ? "active" : ""}`} onClick={() => setTab("eval")}>
          <Activity size={16} /> Evaluation
        </button>
        <button
          className={`tab-btn ${tab === "settings" ? "active" : ""}`}
          onClick={() => setTab("settings")}
        >
          <SettingsIcon size={16} /> Settings
        </button>
      </nav>

      {tab === "docs" && <DocumentsAndSearch />}
      {tab === "rag" && <RagAssistant />}
      {tab === "nlp" && <NlpWorkbench />}
      {tab === "eval" && <EvaluationPanel />}
      {tab === "settings" && (
        <div className="card" style={{ maxWidth: "520px" }}>
          <h2>API Authentication Settings</h2>
          <p className="subtitle" style={{ marginBottom: "12px" }}>
            Optional <code>X-API-Key</code> header when backend multi-tenant authentication is enabled.
          </p>
          <form onSubmit={handleSaveKey} style={{ display: "grid", gap: "10px" }}>
            <input
              className="input"
              type="password"
              placeholder="Enter X-API-Key (leave empty if auth is disabled)"
              value={apiKey}
              onChange={(e) => setApiKey(e.target.value)}
            />
            <div className="row">
              <button className="btn" type="submit">
                Save API Key
              </button>
              {savedNotice && <span className="badge badge-ok">Saved</span>}
            </div>
          </form>
        </div>
      )}
    </div>
  );
}

export default App;
