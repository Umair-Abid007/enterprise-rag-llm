import { useState, useEffect, useRef } from "react"
import ReactMarkdown from "react-markdown"
import remarkGfm from "remark-gfm"
import {
  Upload, Send, Trash2, FileText,
  ChevronDown, ChevronUp, Download, History,
  CheckCircle, Loader, RefreshCw
} from "lucide-react"
import {
  uploadDocument, getDocuments, deleteDocument,
  agentQuery, getHistory, deleteHistoryEntry,
  generateReport, downloadReport, getStats
} from "./utils/api"

// ── Helpers ────────────────────────────────────────────────────
const qualityColor = (q) => ({
  high: "#22c55e", medium: "#f59e0b", low: "#ef4444"
}[q] || "#94a3b8")

const toolColor = (tool) => ({
  document_retrieval: "#3b82f6",
  summarization: "#8b5cf6",
  structured_extraction: "#f59e0b",
  report_generation: "#10b981"
}[tool] || "#94a3b8")

const toolIcon = (tool) => ({
  document_retrieval: "🔍",
  summarization: "📝",
  structured_extraction: "🔬",
  report_generation: "📊"
}[tool] || "⚙️")

export default function App() {
  // ── State ────────────────────────────────────────────────────
  const [activeTab, setActiveTab] = useState("chat")
  const [documents, setDocuments] = useState([])
  const [messages, setMessages] = useState([])
  const [input, setInput] = useState("")
  const [loading, setLoading] = useState(false)
  const [uploading, setUploading] = useState(false)
  const [uploadProgress, setUploadProgress] = useState(0)
  const [history, setHistory] = useState([])
  const [stats, setStats] = useState(null)
  const [expandedMsg, setExpandedMsg] = useState(null)
  const [expandedHistory, setExpandedHistory] = useState(null)
  const [dragOver, setDragOver] = useState(false)
  const [error, setError] = useState(null)
  const [generatingReport, setGeneratingReport] = useState(false)
  const messagesEndRef = useRef(null)
  const fileInputRef = useRef(null)

  // ── Effects ──────────────────────────────────────────────────
  useEffect(() => {
    fetchDocuments()
    fetchStats()
  }, [])

  useEffect(() => {
    if (activeTab === "history") fetchHistory()
    if (activeTab === "stats") fetchStats()
  }, [activeTab])

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" })
  }, [messages])

  // ── Fetch functions ──────────────────────────────────────────
  const fetchDocuments = async () => {
    try {
      const docs = await getDocuments()
      setDocuments(docs)
    } catch (e) {
      console.error("Failed to fetch documents:", e)
    }
  }

  const fetchHistory = async () => {
    try {
      const h = await getHistory()
      setHistory(h)
    } catch (e) {
      console.error("Failed to fetch history:", e)
    }
  }

  const fetchStats = async () => {
    try {
      const s = await getStats()
      setStats(s)
    } catch (e) {
      console.error("Failed to fetch stats:", e)
    }
  }

  // ── Upload ───────────────────────────────────────────────────
  const handleUpload = async (file) => {
    if (!file || !file.name.endsWith(".pdf")) {
      setError("Only PDF files are supported")
      return
    }
    setUploading(true)
    setUploadProgress(0)
    setError(null)
    try {
      const result = await uploadDocument(file, setUploadProgress)
      setDocuments(prev => [...prev, {
        doc_id: result.doc_id,
        filename: result.filename,
        total_pages: result.total_pages,
        total_chunks: result.total_chunks,
        extraction_quality: result.extraction_quality,
        file_size: file.size,
        metadata: {}
      }])
      setError(null)
    } catch (e) {
      setError(e.response?.data?.detail || "Upload failed")
    } finally {
      setUploading(false)
      setUploadProgress(0)
    }
  }

  const handleDrop = (e) => {
    e.preventDefault()
    setDragOver(false)
    const file = e.dataTransfer.files[0]
    if (file) handleUpload(file)
  }

  const handleDeleteDoc = async (docId) => {
    try {
      await deleteDocument(docId)
      setDocuments(prev => prev.filter(d => d.doc_id !== docId))
    } catch (e) {
      setError("Failed to delete document")
    }
  }

  // ── Chat ─────────────────────────────────────────────────────
  const handleSend = async () => {
    if (!input.trim() || loading) return
    const query = input.trim()
    setInput("")
    setLoading(true)
    setError(null)

    setMessages(prev => [...prev, {
      role: "user",
      content: query,
      timestamp: Date.now()
    }])

    try {
      const history_context = messages.slice(-6).map(m => ({
        role: m.role,
        content: m.content
      }))

      const response = await agentQuery(query, { history: history_context })

      setMessages(prev => [...prev, {
        role: "assistant",
        content: response.answer,
        tools_used: response.tools_used,
        tool_outputs: response.tool_outputs,
        agent_reasoning: response.agent_reasoning,
        retrieval_score: response.retrieval_score,
        response_time: response.response_time,
        tokens_used: response.tokens_used,
        sources: response.sources,
        model: response.model,
        log_id: response.log_id,
        raw_response: response,
        timestamp: Date.now()
      }])
    } catch (e) {
      const msg = e.response?.data?.detail || e.message || "Query failed"
      setError(msg)
      setMessages(prev => [...prev, {
        role: "assistant",
        content: `⚠️ Error: ${msg}`,
        tools_used: [],
        timestamp: Date.now()
      }])
    } finally {
      setLoading(false)
    }
  }

  // ── Report ───────────────────────────────────────────────────
  const handleGenerateReport = async (msg) => {
    if (!msg.raw_response) return
    setGeneratingReport(true)
    try {
      const result = await generateReport({
        query: messages[messages.indexOf(msg) - 1]?.content || "Query",
        answer: msg.content,
        tools_used: msg.tools_used || [],
        sources: msg.sources || [],
        agent_reasoning: msg.agent_reasoning || "",
        retrieval_score: msg.retrieval_score || 0,
        response_time: msg.response_time || 0,
        model_used: msg.model || "unknown"
      })
      if (result.success) {
        downloadReport(result.filename)
      }
    } catch (e) {
      setError("Report generation failed")
    } finally {
      setGeneratingReport(false)
    }
  }

  // ── Delete history ───────────────────────────────────────────
  const handleDeleteHistory = async (id) => {
    try {
      await deleteHistoryEntry(id)
      setHistory(prev => prev.filter(h => h.id !== id))
    } catch (e) {
      setError("Failed to delete history entry")
    }
  }

  // ── Styles ───────────────────────────────────────────────────
  const s = {
    app: {
      display: "flex", height: "100vh", fontFamily: "'IBM Plex Sans', sans-serif",
      background: "#0f1117", color: "#e2e8f0", overflow: "hidden"
    },
    sidebar: {
      width: "300px", minWidth: "300px", background: "#1a1d27",
      borderRight: "1px solid #2d3148", display: "flex",
      flexDirection: "column", overflow: "hidden"
    },
    sidebarHeader: {
      padding: "20px 16px 12px", borderBottom: "1px solid #2d3148"
    },
    logo: {
      fontSize: "16px", fontWeight: "700", color: "#7c6af7",
      letterSpacing: "0.5px", marginBottom: "4px"
    },
    logoSub: { fontSize: "11px", color: "#64748b" },
    uploadZone: {
      margin: "12px", border: `2px dashed ${dragOver ? "#7c6af7" : "#2d3148"}`,
      borderRadius: "10px", padding: "16px", textAlign: "center",
      cursor: "pointer", transition: "all 0.2s",
      background: dragOver ? "#1e1b4b22" : "transparent"
    },
    docList: { flex: 1, overflowY: "auto", padding: "8px 12px" },
    docItem: {
      background: "#21253a", borderRadius: "8px", padding: "10px 12px",
      marginBottom: "8px", display: "flex", alignItems: "flex-start",
      gap: "8px", border: "1px solid #2d3148"
    },
    main: { flex: 1, display: "flex", flexDirection: "column", overflow: "hidden" },
    tabBar: {
      display: "flex", borderBottom: "1px solid #2d3148",
      background: "#1a1d27", padding: "0 16px"
    },
    tab: (active) => ({
      padding: "14px 20px", cursor: "pointer", fontSize: "13px",
      fontWeight: active ? "600" : "400",
      color: active ? "#7c6af7" : "#64748b",
      borderBottom: active ? "2px solid #7c6af7" : "2px solid transparent",
      transition: "all 0.2s", background: "none", border: "none",
     }),
    chatArea: { flex: 1, overflowY: "auto", padding: "20px 24px" },
    msgWrap: (role) => ({
      display: "flex", gap: "12px", marginBottom: "20px",
      flexDirection: role === "user" ? "row-reverse" : "row"
    }),
    avatar: (role) => ({
      width: "32px", height: "32px", borderRadius: "50%", flexShrink: 0,
      background: role === "user" ? "#7c6af7" : "#1e293b",
      border: "1px solid #2d3148",
      display: "flex", alignItems: "center", justifyContent: "center",
      fontSize: "14px"
    }),
    bubble: (role) => ({
      maxWidth: "75%", background: role === "user" ? "#3b1f8c" : "#1e2235",
      borderRadius: role === "user" ? "16px 4px 16px 16px" : "4px 16px 16px 16px",
      padding: "12px 16px", border: "1px solid #2d3148", fontSize: "14px",
      lineHeight: "1.6"
    }),
    toolBadge: (tool) => ({
      display: "inline-flex", alignItems: "center", gap: "4px",
      background: `${toolColor(tool)}22`, color: toolColor(tool),
      border: `1px solid ${toolColor(tool)}44`,
      borderRadius: "12px", padding: "2px 8px", fontSize: "11px",
      fontWeight: "600", marginRight: "6px", marginBottom: "4px"
    }),
    inputArea: {
      padding: "16px 24px", borderTop: "1px solid #2d3148",
      background: "#1a1d27", display: "flex", gap: "10px", alignItems: "flex-end"
    },
    input: {
      flex: 1, background: "#21253a", border: "1px solid #2d3148",
      borderRadius: "12px", padding: "12px 16px", color: "#e2e8f0",
      fontSize: "14px", outline: "none", resize: "none",
      fontFamily: "'IBM Plex Sans', sans-serif", minHeight: "44px", maxHeight: "120px"
    },
    sendBtn: {
      background: loading ? "#2d3148" : "#7c6af7", border: "none",
      borderRadius: "12px", padding: "12px 16px", cursor: loading ? "not-allowed" : "pointer",
      color: "white", display: "flex", alignItems: "center", gap: "6px",
      fontSize: "13px", fontWeight: "600", transition: "all 0.2s"
    },
    panel: { flex: 1, overflowY: "auto", padding: "24px" },
    card: {
      background: "#1e2235", border: "1px solid #2d3148",
      borderRadius: "12px", padding: "20px", marginBottom: "16px"
    },
    statGrid: {
      display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: "12px",
      marginBottom: "20px"
    },
    statCard: {
      background: "#21253a", border: "1px solid #2d3148",
      borderRadius: "10px", padding: "16px", textAlign: "center"
    },
    btn: (color) => ({
      background: `${color}22`, color: color,
      border: `1px solid ${color}44`, borderRadius: "8px",
      padding: "6px 12px", cursor: "pointer", fontSize: "12px",
      fontWeight: "600", display: "inline-flex", alignItems: "center", gap: "4px"
    })
  }

  // ── Render ───────────────────────────────────────────────────
  return (
    <div style={s.app}>

      {/* ── Sidebar ── */}
      <div style={s.sidebar}>
        <div style={s.sidebarHeader}>
          <div style={s.logo}>🧠 Enterprise RAG</div>
          <div style={s.logoSub}>Agentic Knowledge Intelligence Platform</div>
        </div>

        {/* Upload Zone */}
        <div
          style={s.uploadZone}
          onDragOver={(e) => { e.preventDefault(); setDragOver(true) }}
          onDragLeave={() => setDragOver(false)}
          onDrop={handleDrop}
          onClick={() => fileInputRef.current?.click()}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept=".pdf"
            style={{ display: "none" }}
            onChange={(e) => handleUpload(e.target.files[0])}
          />
          {uploading ? (
            <div>
              <div style={{ color: "#7c6af7", fontSize: "12px", marginBottom: "6px" }}>
                Uploading... {uploadProgress}%
              </div>
              <div style={{
                height: "4px", background: "#2d3148", borderRadius: "2px"
              }}>
                <div style={{
                  height: "4px", background: "#7c6af7",
                  width: `${uploadProgress}%`, borderRadius: "2px",
                  transition: "width 0.3s"
                }} />
              </div>
            </div>
          ) : (
            <>
              <Upload size={20} color="#7c6af7" style={{ marginBottom: "6px" }} />
              <div style={{ fontSize: "12px", color: "#94a3b8" }}>
                Drop PDF or click to upload
              </div>
            </>
          )}
        </div>

        {/* Error */}
        {error && (
          <div style={{
            margin: "0 12px 8px", background: "#ef444422", border: "1px solid #ef444444",
            borderRadius: "8px", padding: "8px 12px", fontSize: "11px", color: "#ef4444"
          }}>
            ⚠️ {error}
            <span
              style={{ float: "right", cursor: "pointer" }}
              onClick={() => setError(null)}
            >✕</span>
          </div>
        )}

        {/* Document List */}
        <div style={{ padding: "8px 16px 4px", fontSize: "11px", color: "#64748b", fontWeight: "600" }}>
          INDEXED DOCUMENTS ({documents.length})
        </div>
        <div style={s.docList}>
          {documents.length === 0 ? (
            <div style={{ textAlign: "center", color: "#4a5568", fontSize: "12px", padding: "20px 0" }}>
              No documents yet.<br />Upload a PDF to start.
            </div>
          ) : (
            documents.map(doc => (
              <div key={doc.doc_id} style={s.docItem}>
                <FileText size={16} color="#7c6af7" style={{ marginTop: "2px", flexShrink: 0 }} />
                <div style={{ flex: 1, minWidth: 0 }}>
                  <div style={{
                    fontSize: "12px", fontWeight: "600", color: "#e2e8f0",
                    overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap"
                  }}>
                    {doc.filename}
                  </div>
                  <div style={{ fontSize: "10px", color: "#64748b", marginTop: "2px" }}>
                    {doc.total_pages} pages • {doc.total_chunks} chunks
                  </div>
                  <span style={{
                    fontSize: "10px", fontWeight: "600",
                    color: qualityColor(doc.extraction_quality)
                  }}>
                    ● {doc.extraction_quality} quality
                  </span>
                </div>
                <button
                  onClick={() => handleDeleteDoc(doc.doc_id)}
                  style={{
                    background: "none", border: "none", cursor: "pointer",
                    color: "#ef4444", padding: "2px", flexShrink: 0
                  }}
                >
                  <Trash2 size={13} />
                </button>
              </div>
            ))
          )}
        </div>

       {/* Tools Info */}
        <div style={{
          padding: "12px 16px", borderTop: "1px solid #2d3148",
          fontSize: "10px", color: "#4a5568"
        }}>
          <div style={{ fontWeight: "600", marginBottom: "6px", color: "#64748b" }}>
            AGENT TOOLS — Click to use
          </div>
          {[
            { icon: "🔍", name: "Document Retrieval", prompt: "Find information about " },
            { icon: "📝", name: "Summarization", prompt: "Summarize the key points in this document" },
            { icon: "🔬", name: "Structured Extraction", prompt: "Extract all dates, names, numbers and key policies from this document" },
            { icon: "📊", name: "Report Generation", prompt: "Generate a formal report on the main topics in this document" }
          ].map(tool => (
            <div
              key={tool.name}
              onClick={() => {
                setInput(tool.prompt)
                setActiveTab("chat")
              }}
              style={{
                marginBottom: "6px",
                padding: "6px 8px",
                borderRadius: "6px",
                cursor: "pointer",
                background: "#21253a",
                border: "1px solid #2d3148",
                color: "#94a3b8",
                transition: "all 0.2s",
                display: "flex",
                alignItems: "center",
                gap: "6px"
              }}
              onMouseEnter={e => {
                e.currentTarget.style.background = "#2d3148"
                e.currentTarget.style.color = "#7c6af7"
              }}
              onMouseLeave={e => {
                e.currentTarget.style.background = "#21253a"
                e.currentTarget.style.color = "#94a3b8"
              }}
            >
              {tool.icon} {tool.name}
            </div>
          ))}
        </div>
      </div>

      {/* ── Main Content ── */}
      <div style={s.main}>

        {/* Tab Bar */}
        <div style={s.tabBar}>
          {[
            { id: "chat", label: "💬 Agent Chat" },
            { id: "history", label: "📋 Query History" },
            { id: "stats", label: "📊 MLflow Stats" }
          ].map(tab => (
            <button
              key={tab.id}
              style={s.tab(activeTab === tab.id)}
              onClick={() => setActiveTab(tab.id)}
            >
              {tab.label}
            </button>
          ))}
        </div>

        {/* ── Chat Tab ── */}
        {activeTab === "chat" && (
          <>
            <div style={s.chatArea}>
              {messages.length === 0 && (
                <div style={{ textAlign: "center", padding: "60px 20px", color: "#4a5568" }}>
                  <div style={{ fontSize: "48px", marginBottom: "16px" }}>🧠</div>
                  <div style={{ fontSize: "18px", fontWeight: "700", color: "#7c6af7", marginBottom: "8px" }}>
                    Agentic RAG Ready
                  </div>
                  <div style={{ fontSize: "13px", maxWidth: "400px", margin: "0 auto", lineHeight: "1.6" }}>
                    Upload a PDF and ask anything. The agent will automatically
                    select the best tools to answer your question.
                  </div>
                  <div style={{ marginTop: "20px", display: "flex", gap: "8px", justifyContent: "center", flexWrap: "wrap" }}>
                    {["Summarize this document", "Extract all dates and deadlines",
                      "Generate a report on policies", "What are the key findings?"].map(q => (
                      <button
                        key={q}
                        onClick={() => setInput(q)}
                        style={{
                          background: "#21253a", border: "1px solid #2d3148",
                          borderRadius: "20px", padding: "6px 14px",
                          color: "#94a3b8", fontSize: "12px", cursor: "pointer"
                        }}
                      >
                        {q}
                      </button>
                    ))}
                  </div>
                </div>
              )}

              {messages.map((msg, i) => (
                <div key={i} style={s.msgWrap(msg.role)}>
                  <div style={s.avatar(msg.role)}>
                    {msg.role === "user" ? "👤" : "🤖"}
                  </div>
                  <div style={{ maxWidth: "75%" }}>
                    <div style={s.bubble(msg.role)}>
                      <ReactMarkdown remarkPlugins={[remarkGfm]}>
                        {msg.content}
                      </ReactMarkdown>
                    </div>

                    {/* Agent metadata */}
                    {msg.role === "assistant" && msg.tools_used && msg.tools_used.length > 0 && (
                      <div style={{ marginTop: "8px" }}>

                        {/* Tool badges */}
                        <div style={{ marginBottom: "6px" }}>
                          {msg.tools_used.map(tool => (
                            <span key={tool} style={s.toolBadge(tool)}>
                              {toolIcon(tool)} {tool.replace(/_/g, " ")}
                            </span>
                          ))}
                        </div>

                        {/* Metrics row */}
                        <div style={{
                          display: "flex", gap: "12px", fontSize: "11px",
                          color: "#64748b", flexWrap: "wrap"
                        }}>
                          {msg.retrieval_score > 0 && (
                            <span>📈 Score: {msg.retrieval_score.toFixed(3)}</span>
                          )}
                          {msg.response_time > 0 && (
                            <span>⏱️ {msg.response_time.toFixed(1)}s</span>
                          )}
                          {msg.tokens_used > 0 && (
                            <span>🔤 {msg.tokens_used} tokens</span>
                          )}
                          {msg.model && (
                            <span>🤖 {msg.model}</span>
                          )}
                        </div>

                        {/* Expand agent reasoning */}
                        <button
                          onClick={() => setExpandedMsg(expandedMsg === i ? null : i)}
                          style={{
                            background: "none", border: "none", cursor: "pointer",
                            color: "#7c6af7", fontSize: "11px", padding: "4px 0",
                            display: "flex", alignItems: "center", gap: "4px"
                          }}
                        >
                          {expandedMsg === i ? <ChevronUp size={12} /> : <ChevronDown size={12} />}
                          {expandedMsg === i ? "Hide" : "Show"} agent reasoning
                        </button>

                        {expandedMsg === i && (
                          <div style={{
                            background: "#21253a", border: "1px solid #2d3148",
                            borderRadius: "8px", padding: "12px", marginTop: "4px",
                            fontSize: "11px", color: "#94a3b8", lineHeight: "1.6"
                          }}>
                            <div style={{ fontWeight: "600", color: "#7c6af7", marginBottom: "6px" }}>
                              🧠 Agent Reasoning
                            </div>
                            {msg.agent_reasoning}

                            {/* Tool outputs */}
                            {msg.tool_outputs && Object.entries(msg.tool_outputs).map(([key, output]) => (
                              <div key={key} style={{
                                marginTop: "8px", padding: "8px",
                                background: "#1a1d27", borderRadius: "6px",
                                borderLeft: `3px solid ${toolColor(key)}`
                              }}>
                                <div style={{ fontWeight: "600", color: toolColor(key), marginBottom: "4px" }}>
                                  {toolIcon(key)} {key.replace(/_/g, " ")}:
                                  {output.success ? " ✓" : " ✗"}
                                </div>
                                <div style={{ fontSize: "10px", color: "#64748b" }}>
                                  {String(output.result || "").substring(0, 200)}...
                                </div>
                              </div>
                            ))}
                          </div>
                        )}

                        {/* Download report button */}
                        <button
                          onClick={() => handleGenerateReport(msg)}
                          disabled={generatingReport}
                          style={{
                            ...s.btn("#10b981"),
                            marginTop: "6px",
                            opacity: generatingReport ? 0.6 : 1
                          }}
                        >
                          <Download size={11} />
                          {generatingReport ? "Generating..." : "Download PDF Report"}
                        </button>
                      </div>
                    )}
                  </div>
                </div>
              ))}

              {loading && (
                <div style={s.msgWrap("assistant")}>
                  <div style={s.avatar("assistant")}>🤖</div>
                  <div style={{
                    ...s.bubble("assistant"),
                    display: "flex", alignItems: "center", gap: "8px"
                  }}>
                    <div style={{
                      width: "8px", height: "8px", borderRadius: "50%",
                      background: "#7c6af7", animation: "pulse 1s infinite"
                    }} />
                    <span style={{ fontSize: "13px", color: "#64748b" }}>
                      Agent is thinking and selecting tools...
                    </span>
                  </div>
                </div>
              )}
              <div ref={messagesEndRef} />
            </div>

            {/* Input */}
            <div style={s.inputArea}>
              <textarea
                style={s.input}
                value={input}
                onChange={e => setInput(e.target.value)}
                onKeyDown={e => {
                  if (e.key === "Enter" && !e.shiftKey) {
                    e.preventDefault()
                    handleSend()
                  }
                }}
                placeholder="Ask anything about your documents... (Enter to send)"
                rows={1}
              />
              <button style={s.sendBtn} onClick={handleSend} disabled={loading}>
                {loading ? <Loader size={16} /> : <Send size={16} />}
                {loading ? "Processing" : "Send"}
              </button>
            </div>
          </>
        )}

        {/* ── History Tab ── */}
        {activeTab === "history" && (
          <div style={s.panel}>
            <div style={{
              display: "flex", justifyContent: "space-between",
              alignItems: "center", marginBottom: "20px"
            }}>
              <h2 style={{ margin: 0, fontSize: "18px", color: "#e2e8f0" }}>
                📋 Query History
              </h2>
              <button
                onClick={fetchHistory}
                style={s.btn("#7c6af7")}
              >
                <RefreshCw size={12} /> Refresh
              </button>
            </div>

            {history.length === 0 ? (
              <div style={{
                textAlign: "center", padding: "60px", color: "#4a5568"
              }}>
                <History size={40} style={{ marginBottom: "12px", opacity: 0.3 }} />
                <div>No queries yet. Start chatting!</div>
              </div>
            ) : (
              history.map((entry) => (
                <div key={entry.id} style={s.card}>
                  <div style={{
                    display: "flex", justifyContent: "space-between",
                    alignItems: "flex-start", marginBottom: "10px"
                  }}>
                    <div style={{ flex: 1 }}>
                      <div style={{
                        fontSize: "13px", fontWeight: "600",
                        color: "#7c6af7", marginBottom: "4px"
                      }}>
                        Q: {entry.query}
                      </div>
                      <div style={{ fontSize: "11px", color: "#64748b" }}>
                        {entry.timestamp
                          ? new Date(entry.timestamp).toLocaleString()
                          : "Unknown time"}
                        {entry.tools_used && (
                          <span style={{ marginLeft: "8px" }}>
                            🛠️ {entry.tools_used}
                          </span>
                        )}
                        {entry.response_time && (
                          <span style={{ marginLeft: "8px" }}>
                            ⏱️ {entry.response_time.toFixed(1)}s
                          </span>
                        )}
                        {entry.retrieval_score > 0 && (
                          <span style={{ marginLeft: "8px" }}>
                            📈 {entry.retrieval_score?.toFixed(3)}
                          </span>
                        )}
                      </div>
                    </div>
                    <button
                      onClick={() => handleDeleteHistory(entry.id)}
                      style={{
                        background: "none", border: "none",
                        cursor: "pointer", color: "#ef4444"
                      }}
                    >
                      <Trash2 size={14} />
                    </button>
                  </div>

                  <button
                    onClick={() => setExpandedHistory(
                      expandedHistory === entry.id ? null : entry.id
                    )}
                    style={{
                      background: "none", border: "none", cursor: "pointer",
                      color: "#7c6af7", fontSize: "11px", padding: "0",
                      display: "flex", alignItems: "center", gap: "4px"
                    }}
                  >
                    {expandedHistory === entry.id
                      ? <ChevronUp size={12} />
                      : <ChevronDown size={12} />}
                    {expandedHistory === entry.id ? "Hide" : "Show"} answer
                  </button>

                  {expandedHistory === entry.id && (
                    <div style={{
                      marginTop: "10px", padding: "12px",
                      background: "#21253a", borderRadius: "8px",
                      fontSize: "12px", color: "#94a3b8", lineHeight: "1.6"
                    }}>
                      <ReactMarkdown remarkPlugins={[remarkGfm]}>
                        {entry.answer}
                      </ReactMarkdown>
                    </div>
                  )}
                </div>
              ))
            )}
          </div>
        )}

        {/* ── Stats Tab ── */}
        {activeTab === "stats" && (
          <div style={s.panel}>
            <div style={{
              display: "flex", justifyContent: "space-between",
              alignItems: "center", marginBottom: "20px"
            }}>
              <h2 style={{ margin: 0, fontSize: "18px", color: "#e2e8f0" }}>
                📊 MLflow System Metrics
              </h2>
              <button onClick={fetchStats} style={s.btn("#7c6af7")}>
                <RefreshCw size={12} /> Refresh
              </button>
            </div>

            {stats && (
              <>
                {/* System status */}
                <div style={s.card}>
                  <div style={{
                    fontSize: "13px", fontWeight: "600",
                    color: "#94a3b8", marginBottom: "12px"
                  }}>
                    SYSTEM STATUS
                  </div>
                  <div style={{ fontSize: "13px", marginBottom: "6px" }}>
                    🤖 LLM: <span style={{ color: "#7c6af7" }}>{stats.llm_model}</span>
                  </div>
                  <div style={{ fontSize: "13px", marginBottom: "6px" }}>
                    📐 Embeddings: <span style={{ color: "#7c6af7" }}>{stats.embedding_model}</span>
                  </div>
                  <div style={{ fontSize: "13px", marginBottom: "6px" }}>
                    🗄️ Vector DB: <span style={{ color: "#7c6af7" }}>{stats.vector_db}</span>
                  </div>
                  <div style={{ fontSize: "13px" }}>
                    ✅ Ollama: <span style={{ color: "#22c55e" }}>{stats.ollama_status}</span>
                  </div>
                </div>

                {/* Metrics grid */}
                {stats.system_metrics && (
                  <>
                    <div style={s.statGrid}>
                      {[
                        { label: "Total Queries", value: stats.system_metrics.total_queries, icon: "💬" },
                        { label: "Total Documents", value: stats.system_metrics.total_documents, icon: "📄" },
                        { label: "Avg Response Time", value: `${stats.system_metrics.avg_response_time}s`, icon: "⏱️" },
                        { label: "Avg Retrieval Score", value: stats.system_metrics.avg_retrieval_score?.toFixed(3), icon: "📈" },
                        { label: "Avg Tokens Used", value: stats.system_metrics.avg_tokens_used, icon: "🔤" },
                        { label: "Total Chunks", value: stats.total_chunks, icon: "🔢" }
                      ].map(m => (
                        <div key={m.label} style={s.statCard}>
                          <div style={{ fontSize: "20px", marginBottom: "6px" }}>{m.icon}</div>
                          <div style={{ fontSize: "20px", fontWeight: "700", color: "#7c6af7" }}>
                            {m.value ?? 0}
                          </div>
                          <div style={{ fontSize: "10px", color: "#64748b", marginTop: "4px" }}>
                            {m.label}
                          </div>
                        </div>
                      ))}
                    </div>

                    {/* Most used tools */}
                    {stats.system_metrics.most_used_tools?.length > 0 && (
                      <div style={s.card}>
                        <div style={{
                          fontSize: "13px", fontWeight: "600",
                          color: "#94a3b8", marginBottom: "12px"
                        }}>
                          MOST USED TOOLS
                        </div>
                        {stats.system_metrics.most_used_tools.map(t => (
                          <div key={t.tool} style={{
                            display: "flex", justifyContent: "space-between",
                            alignItems: "center", marginBottom: "8px"
                          }}>
                            <span style={{ fontSize: "12px", color: "#94a3b8" }}>
                              {toolIcon(t.tool)} {t.tool.replace(/_/g, " ")}
                            </span>
                            <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
                              <div style={{
                                height: "6px", width: "100px",
                                background: "#21253a", borderRadius: "3px", overflow: "hidden"
                              }}>
                                <div style={{
                                  height: "6px",
                                  width: `${Math.min(100, (t.count / stats.system_metrics.total_queries) * 100)}%`,
                                  background: toolColor(t.tool), borderRadius: "3px"
                                }} />
                              </div>
                              <span style={{ fontSize: "11px", color: "#64748b", minWidth: "20px" }}>
                                {t.count}
                              </span>
                            </div>
                          </div>
                        ))}
                      </div>
                    )}

                    {/* Available tools */}
                    <div style={s.card}>
                      <div style={{
                        fontSize: "13px", fontWeight: "600",
                        color: "#94a3b8", marginBottom: "12px"
                      }}>
                        AVAILABLE TOOLS
                      </div>
                      {stats.available_tools?.map(tool => (
                        <div key={tool} style={{
                          display: "flex", alignItems: "center", gap: "8px",
                          marginBottom: "8px", fontSize: "12px", color: "#94a3b8"
                        }}>
                          <CheckCircle size={12} color="#22c55e" />
                          {tool}
                        </div>
                      ))}
                    </div>
                  </>
                )}
              </>
            )}
          </div>
        )}
      </div>
    </div>
  )
}