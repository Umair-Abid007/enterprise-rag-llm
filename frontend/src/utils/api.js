import axios from 'axios'

const api = axios.create({
  baseURL: '/api',
  timeout: 600000,
})

// ── Document endpoints ─────────────────────────────────────────
export const uploadDocument = async (file, onProgress) => {
  const formData = new FormData()
  formData.append('file', file)
  const res = await api.post('/upload', formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
    onUploadProgress: e => onProgress && onProgress(Math.round(e.loaded * 100 / e.total))
  })
  return res.data
}

export const getDocuments = async () => {
  const res = await api.get('/documents')
  return res.data
}

export const deleteDocument = async (docId) => {
  const res = await api.delete(`/documents/${docId}`)
  return res.data
}

// ── Basic query endpoint ───────────────────────────────────────
export const queryDocuments = async (query, options = {}) => {
  const res = await api.post('/query', {
    query,
    doc_ids: options.docIds || null,
    top_k: options.topK || null,
    conversation_history: options.history || null
  })
  return res.data
}

// ── Agent query endpoint (new) ─────────────────────────────────
export const agentQuery = async (query, options = {}) => {
  const res = await api.post('/agent/query', {
    query,
    doc_ids: options.docIds || null,
    conversation_history: options.history || null
  })
  return res.data
}

// ── History endpoints (new) ────────────────────────────────────
export const getHistory = async () => {
  const res = await api.get('/history')
  return res.data
}

export const deleteHistoryEntry = async (id) => {
  const res = await api.delete(`/history/${id}`)
  return res.data
}

// ── Report endpoints (new) ─────────────────────────────────────
export const generateReport = async (reportData) => {
  const res = await api.post('/report/generate', reportData)
  return res.data
}

export const downloadReport = (filename) => {
  window.open(`/api/report/download/${filename}`, '_blank')
}

// ── Stats & health ─────────────────────────────────────────────
export const getStats = async () => {
  const res = await api.get('/stats')
  return res.data
}

export const healthCheck = async () => {
  const res = await api.get('/health')
  return res.data
}