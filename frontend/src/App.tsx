import { useCallback, useEffect, useState } from 'react'
import { Header } from './components/Header'
import { InspectionWorkspace } from './components/InspectionWorkspace'
import { UploadWorkspace } from './components/UploadWorkspace'
import {
  InspectionAnalysisResponse,
  InspectionUploadResponse,
  OCREnvironmentStatus,
  RejectedFileError,
  StagedFile,
} from './types/inspection'

const API_BASE_URL = (import.meta.env.VITE_API_URL || 'http://localhost:8000').replace(/\/+$/, '')
const ALLOWED_EXTENSIONS = ['.jpg', '.jpeg', '.png', '.webp']
const ALLOWED_MIME_TYPES = ['image/jpeg', 'image/png', 'image/webp']
const MAX_FILE_SIZE = 10 * 1024 * 1024

function formatFileSize(bytes: number): string {
  if (bytes === 0) return '0 B'
  const k = 1024
  const sizes = ['B', 'KB', 'MB', 'GB']
  const i = Math.floor(Math.log(bytes) / Math.log(k))
  return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i]
}

export default function App() {
  const [isBackendHealthy, setIsBackendHealthy] = useState<boolean | null>(null)
  const [ocrStatus, setOcrStatus] = useState<OCREnvironmentStatus | null>(null)
  const [stagedFiles, setStagedFiles] = useState<StagedFile[]>([])
  const [rejectedFiles, setRejectedFiles] = useState<RejectedFileError[]>([])
  const [processingStage, setProcessingStage] = useState<'idle' | 'uploading' | 'analyzing'>('idle')
  const [processError, setProcessError] = useState<string | null>(null)
  const [selectedDetectorMode, setSelectedDetectorMode] = useState<'pretrained' | 'custom'>('pretrained')
  const [uploadResult, setUploadResult] = useState<InspectionUploadResponse | null>(null)
  const [analysisResult, setAnalysisResult] = useState<InspectionAnalysisResponse | null>(null)
  const [analysisByMode, setAnalysisByMode] = useState<Record<string, InspectionAnalysisResponse>>({})
  const [isDownloadingPdf, setIsDownloadingPdf] = useState(false)

  const checkSystemStatus = useCallback(async () => {
    try {
      const healthRes = await fetch(`${API_BASE_URL}/health`)
      setIsBackendHealthy(healthRes.ok)
      if (healthRes.ok) {
        const ocrRes = await fetch(`${API_BASE_URL}/api/v1/inspections/ocr/status`)
        if (ocrRes.ok) {
          const ocrData: OCREnvironmentStatus = await ocrRes.json()
          setOcrStatus(ocrData)
          if (ocrData.custom_model_available && ocrData.default_detector_mode === 'custom') {
            setSelectedDetectorMode('custom')
          }
        }
      } else {
        setOcrStatus(null)
      }
    } catch {
      setIsBackendHealthy(false)
      setOcrStatus(null)
    }
  }, [])

  useEffect(() => {
    checkSystemStatus()
  }, [checkSystemStatus])

  const handleFilesAdded = (incomingFiles: FileList | File[]) => {
    setProcessError(null)
    const validBatch: StagedFile[] = []
    const invalidBatch: RejectedFileError[] = []

    Array.from(incomingFiles).forEach((file) => {
      const dotIdx = file.name.lastIndexOf('.')
      const ext = dotIdx >= 0 ? file.name.slice(dotIdx).toLowerCase() : ''

      if (
        !ALLOWED_EXTENSIONS.includes(ext) ||
        (!ALLOWED_MIME_TYPES.includes(file.type) && file.type !== '')
      ) {
        invalidBatch.push({
          id: `rej-${file.name}-${Date.now()}-${Math.random()}`,
          filename: file.name,
          sizeFormatted: file.size > 0 ? formatFileSize(file.size) : '',
          reason: 'Unsupported file format. Choose JPG, PNG or WEBP.',
        })
        return
      }

      if (file.size === 0) {
        invalidBatch.push({
          id: `rej-${file.name}-${Date.now()}-${Math.random()}`,
          filename: file.name,
          sizeFormatted: '0 B',
          reason: 'File is empty.',
        })
        return
      }

      if (file.size > MAX_FILE_SIZE) {
        invalidBatch.push({
          id: `rej-${file.name}-${Date.now()}-${Math.random()}`,
          filename: file.name,
          sizeFormatted: formatFileSize(file.size),
          reason: 'Exceeds 10 MB size limit.',
        })
        return
      }

      validBatch.push({
        id: `${file.name}-${file.size}-${Date.now()}-${Math.random()}`,
        file,
        previewUrl: URL.createObjectURL(file),
        sizeFormatted: formatFileSize(file.size),
      })
    })

    if (invalidBatch.length > 0) {
      setRejectedFiles((prev) => [...prev, ...invalidBatch])
    }

    if (validBatch.length > 0) {
      setStagedFiles((prev) => [...prev, ...validBatch])
    }
  }

  const handleRemoveStagedFile = (idToRemove: string) => {
    setStagedFiles((prev) => {
      const target = prev.find((item) => item.id === idToRemove)
      if (target) {
        URL.revokeObjectURL(target.previewUrl)
      }
      return prev.filter((item) => item.id !== idToRemove)
    })
  }

  const handleDismissRejectedFile = (idToRemove: string) => {
    setRejectedFiles((prev) => prev.filter((item) => item.id !== idToRemove))
  }

  const handleClearAllFiles = () => {
    stagedFiles.forEach((item) => URL.revokeObjectURL(item.previewUrl))
    setStagedFiles([])
    setRejectedFiles([])
    setProcessError(null)
  }

  const handleNewInspection = () => {
    handleClearAllFiles()
    setUploadResult(null)
    setAnalysisResult(null)
    setAnalysisByMode({})
    setProcessingStage('idle')
  }

  const runAnalysisForInspection = async (inspectionId: string, mode: 'pretrained' | 'custom') => {
    if (analysisByMode[mode]) {
      setAnalysisResult(analysisByMode[mode])
      setSelectedDetectorMode(mode)
      return
    }

    setProcessingStage('analyzing')
    setProcessError(null)

    try {
      const analyzeResponse = await fetch(`${API_BASE_URL}/api/v1/inspections/${inspectionId}/analyze`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ detector_mode: mode }),
      })

      if (!analyzeResponse.ok) {
        let detail = `Inspection analysis failed (Status ${analyzeResponse.status}).`
        try {
          const errJson = await analyzeResponse.json()
          if (errJson.detail) {
            detail =
              typeof errJson.detail === 'string' ? errJson.detail : JSON.stringify(errJson.detail)
          }
        } catch {
          detail = analyzeResponse.statusText || detail
        }
        throw new Error(detail)
      }

      const analysisData: InspectionAnalysisResponse = await analyzeResponse.json()
      setAnalysisResult(analysisData)
      setSelectedDetectorMode(analysisData.model_info.detector_mode)
      setAnalysisByMode((prev) => ({
        ...prev,
        [analysisData.model_info.detector_mode]: analysisData,
      }))
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : 'Unable to complete label analysis.'
      setProcessError(msg)
    } finally {
      setProcessingStage('idle')
    }
  }

  const handleAnalyze = async () => {
    if (stagedFiles.length === 0 || processingStage !== 'idle') {
      return
    }

    setProcessingStage('uploading')
    setProcessError(null)
    setRejectedFiles([])

    const formData = new FormData()
    stagedFiles.forEach((item) => {
      formData.append('files', item.file)
    })

    try {
      const uploadResponse = await fetch(`${API_BASE_URL}/api/v1/inspections/upload`, {
        method: 'POST',
        body: formData,
      })

      if (!uploadResponse.ok) {
        let errorDetail = `Photograph upload failed (Status ${uploadResponse.status}).`
        try {
          const errJson = await uploadResponse.json()
          if (errJson.detail) {
            errorDetail =
              typeof errJson.detail === 'string'
                ? errJson.detail
                : JSON.stringify(errJson.detail)
          }
        } catch {
          errorDetail = uploadResponse.statusText || errorDetail
        }
        throw new Error(errorDetail)
      }

      const uploadData: InspectionUploadResponse = await uploadResponse.json()
      setUploadResult(uploadData)
      stagedFiles.forEach((item) => URL.revokeObjectURL(item.previewUrl))
      setStagedFiles([])

      await runAnalysisForInspection(uploadData.inspection_id, selectedDetectorMode)
    } catch (err: unknown) {
      const msg =
        err instanceof Error ? err.message : 'Unable to reach inspection service during upload.'
      setProcessError(msg)
      setProcessingStage('idle')
    }
  }

  const handleDownloadReport = async () => {
    if (!uploadResult || !analysisResult) return
    setIsDownloadingPdf(true)
    setProcessError(null)

    try {
      const modeParam = encodeURIComponent(analysisResult.model_info.detector_mode)
      const res = await fetch(
        `${API_BASE_URL}/api/v1/inspections/${uploadResult.inspection_id}/report.pdf?detector_mode=${modeParam}`
      )
      if (!res.ok) {
        let detail = `Failed to generate inspection report (Status ${res.status}).`
        try {
          const errJson = await res.json()
          if (errJson.detail) {
            detail =
              typeof errJson.detail === 'string' ? errJson.detail : JSON.stringify(errJson.detail)
          }
        } catch {
          detail = res.statusText || detail
        }
        throw new Error(detail)
      }

      const blob = await res.blob()
      const downloadUrl = URL.createObjectURL(blob)
      const link = document.createElement('a')
      link.href = downloadUrl
      link.download = `labelguard-inspection-${uploadResult.inspection_id.slice(0, 8)}.pdf`
      document.body.appendChild(link)
      link.click()
      link.remove()
      URL.revokeObjectURL(downloadUrl)
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : 'Unable to download PDF report.'
      setProcessError(msg)
    } finally {
      setIsDownloadingPdf(false)
    }
  }

  const isBusy = processingStage !== 'idle'

  return (
    <div className="app-shell">
      <Header
        showNewInspectionAction={uploadResult !== null}
        disableNewInspection={isBusy}
        onNewInspection={handleNewInspection}
      />

      <main className="app-main">
        {!uploadResult ? (
          <UploadWorkspace
            stagedFiles={stagedFiles}
            rejectedFiles={rejectedFiles}
            processingStage={processingStage}
            processError={processError}
            isBackendHealthy={isBackendHealthy}
            ocrStatus={ocrStatus}
            selectedDetectorMode={selectedDetectorMode}
            onDetectorModeChange={setSelectedDetectorMode}
            onFilesAdded={handleFilesAdded}
            onRemoveStagedFile={handleRemoveStagedFile}
            onDismissRejectedFile={handleDismissRejectedFile}
            onClearAllFiles={handleClearAllFiles}
            onClearProcessError={() => setProcessError(null)}
            onRetryConnection={checkSystemStatus}
            onAnalyze={handleAnalyze}
          />
        ) : (
          <InspectionWorkspace
            apiBaseUrl={API_BASE_URL}
            uploadResult={uploadResult}
            analysisResult={analysisResult}
            analysisByMode={analysisByMode}
            ocrStatus={ocrStatus}
            processingStage={processingStage}
            isDownloadingPdf={isDownloadingPdf}
            processError={processError}
            selectedDetectorMode={selectedDetectorMode}
            onClearProcessError={() => setProcessError(null)}
            onRetryAnalysis={(mode) => runAnalysisForInspection(uploadResult.inspection_id, mode)}
            onSwitchDetectorMode={(mode) => runAnalysisForInspection(uploadResult.inspection_id, mode)}
            onDownloadReport={handleDownloadReport}
            onNewInspection={handleNewInspection}
          />
        )}
      </main>
    </div>
  )
}
