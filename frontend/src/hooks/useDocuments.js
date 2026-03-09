import { useState, useCallback } from 'react'
import { uploadDocument, getDocuments, deleteDocument } from '../utils/api'

export function useDocuments() {
  const [documents, setDocuments] = useState([])
  const [uploading, setUploading] = useState(false)
  const [uploadProgress, setUploadProgress] = useState(0)
  const [error, setError] = useState(null)

  const fetchDocuments = useCallback(async () => {
    try {
      const docs = await getDocuments()
      setDocuments(docs)
    } catch (e) {
      console.error('Failed to fetch documents:', e)
    }
  }, [])

  const upload = useCallback(async (file) => {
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
      return result
    } catch (e) {
      const msg = e.response?.data?.detail || e.message || 'Upload failed'
      setError(msg)
      throw new Error(msg)
    } finally {
      setUploading(false)
      setUploadProgress(0)
    }
  }, [])

  const remove = useCallback(async (docId) => {
    try {
      await deleteDocument(docId)
      setDocuments(prev => prev.filter(d => d.doc_id !== docId))
    } catch (e) {
      setError(e.response?.data?.detail || 'Delete failed')
    }
  }, [])

  return { documents, uploading, uploadProgress, error, upload, remove, fetchDocuments }
}