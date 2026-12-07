import { ChangeEvent, DragEvent, useRef, useState } from 'react'
import { OCREnvironmentStatus, RejectedFileError, StagedFile } from '../types/inspection'

interface UploadWorkspaceProps {
  stagedFiles: StagedFile[]
  rejectedFiles: RejectedFileError[]
  processingStage: 'idle' | 'uploading' | 'analyzing'
  processError: string | null
  isBackendHealthy: boolean | null
  ocrStatus: OCREnvironmentStatus | null
  selectedDetectorMode: 'pretrained' | 'custom'
  onDetectorModeChange: (mode: 'pretrained' | 'custom') => void
  onFilesAdded: (files: FileList | File[]) => void
  onRemoveStagedFile: (id: string) => void
  onDismissRejectedFile: (id: string) => void
  onClearAllFiles: () => void
  onClearProcessError: () => void
  onRetryConnection: () => void
  onAnalyze: () => void
}

export function UploadWorkspace({
  stagedFiles,
  rejectedFiles,
  processingStage,
  processError,
  isBackendHealthy,
  ocrStatus,
  selectedDetectorMode,
  onDetectorModeChange,
  onFilesAdded,
  onRemoveStagedFile,
  onDismissRejectedFile,
  onClearAllFiles,
  onClearProcessError,
  onRetryConnection,
  onAnalyze,
}: UploadWorkspaceProps) {
  const [isDragging, setIsDragging] = useState(false)
  const fileInputRef = useRef<HTMLInputElement>(null)
  const isBusy = processingStage !== 'idle'

  const handleFileChange = (e: ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files.length > 0) {
      onFilesAdded(e.target.files)
      e.target.value = ''
    }
  }

  const handleDragOver = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault()
    if (!isBusy) {
      setIsDragging(true)
    }
  }

  const handleDragLeave = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault()
    setIsDragging(false)
  }

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault()
    setIsDragging(false)
    if (!isBusy && e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      onFilesAdded(e.dataTransfer.files)
    }
  }

  const loadingMessage =
    processingStage === 'uploading'
      ? 'Preparing photographs...'
      : 'Reading packaging text and reviewing declarations...'

  const serviceUnavailable =
    isBackendHealthy === false || (ocrStatus !== null && !ocrStatus.available)

  const unavailableMessage =
    isBackendHealthy === false
      ? 'Unable to connect to the inspection backend. Start the backend server and retry.'
      : ocrStatus && !ocrStatus.available
        ? ocrStatus.error || 'The OCR inspection engine is currently unavailable.'
        : null

  return (
    <div className="upload-page">
      <div className="page-intro">
        <h1 className="page-heading">New inspection</h1>
        <p className="page-subheading">Upload packaging photographs to review product declarations.</p>
      </div>

      <section className="surface-panel" aria-labelledby="upload-surface-title">
        <div className="surface-header">
          <h2 id="upload-surface-title" className="section-heading">
            Product photographs
          </h2>
          {stagedFiles.length > 0 && (
            <div className="surface-header-actions">
              <button
                type="button"
                className="btn-link"
                onClick={() => fileInputRef.current?.click()}
                disabled={isBusy}
              >
                Add photographs
              </button>
              <button
                type="button"
                className="btn-link btn-link-danger"
                onClick={onClearAllFiles}
                disabled={isBusy}
              >
                Clear all
              </button>
            </div>
          )}
        </div>

        <input
          type="file"
          ref={fileInputRef}
          onChange={handleFileChange}
          multiple
          accept=".jpg,.jpeg,.png,.webp,image/jpeg,image/png,image/webp"
          className="visually-hidden"
          aria-label="Browse packaging photographs"
        />

        {stagedFiles.length === 0 ? (
          <div
            className={`dropzone ${isDragging ? 'dropzone-active' : ''}`}
            onDragOver={handleDragOver}
            onDragLeave={handleDragLeave}
            onDrop={handleDrop}
            onClick={() => !isBusy && fileInputRef.current?.click()}
            role="button"
            tabIndex={0}
            onKeyDown={(e) => {
              if (!isBusy && (e.key === 'Enter' || e.key === ' ')) {
                e.preventDefault()
                fileInputRef.current?.click()
              }
            }}
          >
            <svg
              className="dropzone-icon"
              width="28"
              height="28"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.5"
              strokeLinecap="round"
              strokeLinejoin="round"
              aria-hidden="true"
            >
              <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
              <polyline points="17 8 12 3 7 8" />
              <line x1="12" y1="3" x2="12" y2="15" />
            </svg>
            <p className="dropzone-title">Drag and drop your photographs</p>
            <button
              type="button"
              className="btn-secondary"
              onClick={(e) => {
                e.stopPropagation()
                fileInputRef.current?.click()
              }}
              disabled={isBusy}
            >
              Browse files
            </button>
            <p className="dropzone-meta">JPG, PNG or WEBP · Up to 10 MB per image</p>
            <p className="dropzone-guidance">
              Include the front, back and declaration panels of the same product.
            </p>
          </div>
        ) : (
          <div
            className={`staged-drop-wrapper ${isDragging ? 'dropzone-active' : ''}`}
            onDragOver={handleDragOver}
            onDragLeave={handleDragLeave}
            onDrop={handleDrop}
          >
            <ul className="staged-list" aria-label="Selected photographs">
              {stagedFiles.map((item) => (
                <li key={item.id} className="staged-row">
                  <img src={item.previewUrl} alt={item.file.name} className="staged-thumb" />
                  <div className="staged-info">
                    <span className="staged-filename" title={item.file.name}>
                      {item.file.name}
                    </span>
                    <span className="staged-size">{item.sizeFormatted}</span>
                  </div>
                  <button
                    type="button"
                    className="btn-row-remove"
                    onClick={() => onRemoveStagedFile(item.id)}
                    disabled={isBusy}
                    aria-label={`Remove ${item.file.name}`}
                  >
                    Remove
                  </button>
                </li>
              ))}
            </ul>
            <p className="staged-hint">
              Drop additional photographs here or select Add photographs to include more panels of the same product.
            </p>
          </div>
        )}

        {rejectedFiles.length > 0 && (
          <ul className="rejected-list" aria-live="polite">
            {rejectedFiles.map((rej) => (
              <li key={rej.id} className="rejected-row">
                <div className="rejected-details">
                  <span className="rejected-name">{rej.filename}</span>
                  {rej.sizeFormatted && <span className="rejected-size">({rej.sizeFormatted})</span>}
                  <span className="rejected-reason">{rej.reason}</span>
                </div>
                <button
                  type="button"
                  className="btn-dismiss"
                  onClick={() => onDismissRejectedFile(rej.id)}
                  aria-label={`Dismiss error for ${rej.filename}`}
                >
                  Dismiss
                </button>
              </li>
            ))}
          </ul>
        )}

        <details className="settings-disclosure">
          <summary className="settings-summary">Analysis settings</summary>
          <div className="settings-body">
            <label htmlFor="detector-mode-select" className="settings-label">
              Text detector
            </label>
            <select
              id="detector-mode-select"
              className="select-input"
              value={selectedDetectorMode}
              onChange={(e) => onDetectorModeChange(e.target.value as 'pretrained' | 'custom')}
              disabled={isBusy}
            >
              <option value="pretrained">Standard detector</option>
              <option value="custom" disabled={!ocrStatus?.custom_model_available}>
                Fine-tuned detector {!ocrStatus?.custom_model_available ? '(Weights unavailable)' : ''}
              </option>
            </select>
            {!ocrStatus?.custom_model_available && (
              <p className="settings-note">
                Fine-tuned detector weights are not yet installed; inspection will use the standard detector.
              </p>
            )}
          </div>
        </details>
      </section>

      {serviceUnavailable && unavailableMessage && (
        <div className="inline-notice inline-notice-error" role="alert">
          <span>{unavailableMessage}</span>
          <button type="button" className="btn-link" onClick={onRetryConnection}>
            Retry connection
          </button>
        </div>
      )}

      {processError && (
        <div className="inline-notice inline-notice-error" role="alert">
          <span>{processError}</span>
          <button type="button" className="btn-link" onClick={onClearProcessError}>
            Dismiss
          </button>
        </div>
      )}

      {isBusy && (
        <div className="inline-notice inline-notice-loading" role="status" aria-live="polite">
          <span className="spinner" aria-hidden="true" />
          <span>{loadingMessage}</span>
        </div>
      )}

      <div className="upload-footer-actions">
        <button
          type="button"
          className="btn-primary"
          onClick={onAnalyze}
          disabled={isBusy || stagedFiles.length === 0 || isBackendHealthy === false}
        >
          {isBusy ? 'Analyzing photographs...' : 'Analyze photographs'}
        </button>
      </div>
    </div>
  )
}
