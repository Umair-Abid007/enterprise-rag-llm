import { useState, useCallback } from 'react'
import { queryDocuments } from '../utils/api'

export function useChat() {
  const [messages, setMessages] = useState([])
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)

  const sendMessage = useCallback(async (query, options = {}) => {
    if (!query.trim()) return

    const userMsg = { role: 'user', content: query, timestamp: Date.now() }
    setMessages(prev => [...prev, userMsg])
    setLoading(true)
    setError(null)

    const history = messages.slice(-6).map(m => ({ role: m.role, content: m.content }))

    try {
      const response = await queryDocuments(query, { ...options, history })
      setMessages(prev => [...prev, {
        role: 'assistant',
        content: response.answer,
        chunks: response.retrieved_chunks,
        sources: response.sources,
        model: response.model,
        tokens: response.tokens_used,
        timestamp: Date.now()
      }])
      return response
    } catch (e) {
      const msg = e.response?.data?.detail || e.message || 'Query failed'
      setError(msg)
      setMessages(prev => [...prev, {
        role: 'assistant',
        content: `Error: ${msg}`,
        chunks: [],
        sources: [],
        timestamp: Date.now()
      }])
    } finally {
      setLoading(false)
    }
  }, [messages])

  const clearChat = useCallback(() => setMessages([]), [])

  return { messages, loading, error, sendMessage, clearChat }
}