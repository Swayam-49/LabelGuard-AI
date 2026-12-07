import { useState } from 'react'
import {
  ComplianceStatus,
  FieldEvidence,
  InspectionAnalysisResponse,
  InspectionUploadResponse,
  OCREnvironmentStatus,
  OCRImageResult,
  UploadedFileMetadata,
} from '../types/inspection'

interface InspectionWorkspaceProps {
  apiBaseUrl: string
  uploadResult: InspectionUploadResponse
  analysisResult: InspectionAnalysisResponse | null
  analysisByMode: Record<string, InspectionAnalysisResponse>
  ocrStatus: OCREnvironmentStatus | null
  processingStage: 'idle' | 'uploading' | 'analyzing'
  isDownloadingPdf: boolean
  processError: string | null
  selectedDetectorMode: 'pretrained' | 'custom'
  onClearProcessError: () => void
  onRetryAnalysis: (mode: 'pretrained' | 'custom') => void
  onSwitchDetectorMode: (mode: 'pretrained' | 'custom') => void
  onDownloadReport: () => void
  onNewInspection: () => void
}

function formatConfidence(conf: number | null | undefined): string {
  if (conf === null || conf === undefined) return '—'
  return `${(conf * 100).toFixed(1)}%`
}

function polygonPointsAttr(polygon: number[][]): string {
  return polygon.map((pt) => `${pt[0]},${pt[1]}`).join(' ')
}

function polygonMatches(a: number[][], b: number[][]): boolean {
  if (a.length !== b.length) return false
  return a.every(
    (pt, idx) => Math.abs(pt[0] - b[idx][0]) < 1.5 && Math.abs(pt[1] - b[idx][1]) < 1.5
  )
}

function displayComplianceStatus(status: ComplianceStatus): string {
  if (status === 'Requires manual verification') return 'Manual review'
  return status
}

function complianceStatusClass(status: ComplianceStatus): string {
  switch (status) {
    case 'Detected':
      return 'status-neutral-strong'
    case 'Potential issue':
      return 'status-issue'
    case 'Requires manual verification':
      return 'status-warning'
    case 'Not detected':
      return 'status-neutral'
    case 'Not applicable':
      return 'status-muted'
  }
}

function uniqueEvidenceSources(
  evidenceItems: FieldEvidence[]
): { file_id: string; original_filename: string }[] {
  const seen = new Set<string>()
  const sources: { file_id: string; original_filename: string }[] = []
  for (const ev of evidenceItems) {
    if (!seen.has(ev.file_id)) {
      seen.add(ev.file_id)
      sources.push({ file_id: ev.file_id, original_filename: ev.original_filename })
    }
  }
  return sources
}

export function InspectionWorkspace({
  apiBaseUrl,
  uploadResult,
  analysisResult,
  analysisByMode,
  ocrStatus,
  processingStage,
  isDownloadingPdf,
  processError,
  selectedDetectorMode,
  onClearProcessError,
  onRetryAnalysis,
  onSwitchDetectorMode,
  onDownloadReport,
  onNewInspection,
}: InspectionWorkspaceProps) {
  const [selectedFileId, setSelectedFileId] = useState<string | null>(
    uploadResult.files[0]?.file_id ?? null
  )
  const [highlightedPolygons, setHighlightedPolygons] = useState<number[][][]>([])
  const [activeEvidenceKey, setActiveEvidenceKey] = useState<string | null>(null)
  const [selectedRegionId, setSelectedRegionId] = useState<string | null>(null)
  const [showAllPolygons, setShowAllPolygons] = useState(true)
  const [zoomLevel, setZoomLevel] = useState<number>(1)
  const [activeTab, setActiveTab] = useState<'declarations' | 'screening' | 'raw'>('declarations')
  const [screeningFilter, setScreeningFilter] = useState<'all' | 'attention'>('all')

  const isBusy = processingStage !== 'idle'

  const activeUploadedFile: UploadedFileMetadata | undefined =
    uploadResult.files.find((f) => f.file_id === selectedFileId) || uploadResult.files[0]

  const activeImageResult: OCRImageResult | undefined =
    analysisResult?.images.find((img) => img.file_id === activeUploadedFile?.file_id) ||
    analysisResult?.images[0]

  const reliableProductName = analysisResult?.extracted_fields.find(
    (f) => f.field_key === 'product_name' && f.status === 'extracted' && f.value
  )?.value

  const focusEvidence = (
    evidenceItems: FieldEvidence[],
    sourceKey: string,
    preferredFileId?: string
  ) => {
    if (!evidenceItems || evidenceItems.length === 0) return
    const targetFileId = preferredFileId || evidenceItems[0].file_id
    setSelectedFileId(targetFileId)
    setHighlightedPolygons(
      evidenceItems.filter((ev) => ev.file_id === targetFileId).map((ev) => ev.polygon)
    )
    setActiveEvidenceKey(sourceKey)
    setSelectedRegionId(null)
    setShowAllPolygons(true)
  }

  const clearSelection = () => {
    setHighlightedPolygons([])
    setActiveEvidenceKey(null)
    setSelectedRegionId(null)
  }

  const selectedRegion = activeImageResult?.text_regions.find(
    (r) => r.region_id === selectedRegionId
  )

  const reviewCount =
    (analysisResult?.compliance_summary.potential_issue_count ?? 0) +
    (analysisResult?.compliance_summary.manual_verification_count ?? 0)

  const filteredRules = (analysisResult?.compliance_results ?? []).filter((rule) => {
    if (screeningFilter === 'attention') {
      return (
        rule.status === 'Potential issue' || rule.status === 'Requires manual verification'
      )
    }
    return true
  })

  const activeImageWidth = activeImageResult?.image_width ?? activeUploadedFile?.width ?? 0
  const activeImageHeight = activeImageResult?.image_height ?? activeUploadedFile?.height ?? 0

  return (
    <div className="results-page">
      <div className="results-header">
        <div>
          <h1 className="page-heading">Inspection results</h1>
          {reliableProductName && <p className="results-product-name">{reliableProductName}</p>}
        </div>
        <div className="results-header-actions">
          {analysisResult && (
            <button
              type="button"
              className="btn-primary"
              onClick={onDownloadReport}
              disabled={isBusy || isDownloadingPdf}
            >
              {isDownloadingPdf ? 'Generating report...' : 'Download report'}
            </button>
          )}
          <button
            type="button"
            className="btn-secondary"
            onClick={onNewInspection}
            disabled={isBusy}
          >
            New inspection
          </button>
        </div>
      </div>

      {processingStage === 'analyzing' && (
        <div className="inline-notice inline-notice-loading" role="status" aria-live="polite">
          <span className="spinner" aria-hidden="true" />
          <span>Reading packaging text and reviewing declarations...</span>
        </div>
      )}

      {processError && (
        <div className="inline-notice inline-notice-error" role="alert">
          <span>{processError}</span>
          <div className="notice-actions">
            {!analysisResult && !isBusy && (
              <button
                type="button"
                className="btn-link"
                onClick={() => onRetryAnalysis(selectedDetectorMode)}
              >
                Retry analysis
              </button>
            )}
            <button type="button" className="btn-link" onClick={onClearProcessError}>
              Dismiss
            </button>
          </div>
        </div>
      )}

      <div className="review-grid">
        <section className="viewer-column" aria-label="Packaging photograph viewer">
          <div className="viewer-surface">
            <div className="viewer-toolbar">
              <div className="zoom-controls" role="group" aria-label="Image zoom controls">
                <button
                  type="button"
                  className="btn-icon"
                  onClick={() => setZoomLevel((z) => Math.max(1, Number((z - 0.25).toFixed(2))))}
                  disabled={zoomLevel <= 1}
                  aria-label="Zoom out"
                >
                  &minus;
                </button>
                <button
                  type="button"
                  className="btn-zoom-reset"
                  onClick={() => setZoomLevel(1)}
                  disabled={zoomLevel === 1}
                  title="Reset zoom"
                >
                  {Math.round(zoomLevel * 100)}%
                </button>
                <button
                  type="button"
                  className="btn-icon"
                  onClick={() => setZoomLevel((z) => Math.min(2.5, Number((z + 0.25).toFixed(2))))}
                  disabled={zoomLevel >= 2.5}
                  aria-label="Zoom in"
                >
                  +
                </button>
              </div>

              <div className="viewer-toolbar-right">
                {highlightedPolygons.length > 0 && (
                  <button type="button" className="btn-link" onClick={clearSelection}>
                    Clear highlight
                  </button>
                )}
                {analysisResult && (
                  <label className="checkbox-toggle">
                    <input
                      type="checkbox"
                      checked={showAllPolygons}
                      onChange={(e) => setShowAllPolygons(e.target.checked)}
                    />
                    <span>Show detected text</span>
                  </label>
                )}
              </div>
            </div>

            {activeUploadedFile && (
              <div className="viewer-stage">
                <div className="viewer-zoom-frame" style={{ width: `${zoomLevel * 100}%` }}>
                  <img
                    src={`${apiBaseUrl}/api/v1/inspections/${uploadResult.inspection_id}/files/${activeUploadedFile.file_id}`}
                    alt={activeUploadedFile.original_filename}
                    className="viewer-image"
                  />
                  {analysisResult && activeImageResult && showAllPolygons && (
                    <svg
                      className="viewer-svg"
                      viewBox={`0 0 ${activeImageResult.image_width} ${activeImageResult.image_height}`}
                      preserveAspectRatio="xMidYMid meet"
                    >
                      {activeImageResult.text_regions.map((region) => {
                        const isEvidenceMatch = highlightedPolygons.some((hp) =>
                          polygonMatches(hp, region.polygon)
                        )
                        const isRegionSelected = selectedRegionId === region.region_id
                        const isHighlighted = isEvidenceMatch || isRegionSelected
                        const isLowConf = region.confidence < 0.7
                        return (
                          <polygon
                            key={region.region_id}
                            points={polygonPointsAttr(region.polygon)}
                            className={`ocr-poly ${
                              isHighlighted
                                ? 'ocr-poly-highlighted'
                                : isLowConf
                                  ? 'ocr-poly-low'
                                  : 'ocr-poly-normal'
                            }`}
                            onClick={() => {
                              setSelectedRegionId(region.region_id)
                              setHighlightedPolygons([])
                              setActiveEvidenceKey(null)
                            }}
                          >
                            <title>{`${region.text} (OCR confidence ${formatConfidence(region.confidence)})`}</title>
                          </polygon>
                        )
                      })}
                    </svg>
                  )}
                </div>
              </div>
            )}

            <div className="viewer-caption-bar">
              {selectedRegion ? (
                <div className="selected-region-caption">
                  <span className="caption-label">Selected text:</span>
                  <span className="caption-value">{selectedRegion.text}</span>
                  <span className="caption-conf">
                    ({formatConfidence(selectedRegion.confidence)})
                  </span>
                </div>
              ) : activeUploadedFile ? (
                <div className="viewer-file-meta">
                  <span>{activeUploadedFile.original_filename}</span>
                  {activeImageWidth > 0 && activeImageHeight > 0 && (
                    <span className="tabular-nums">
                      {activeImageWidth} &times; {activeImageHeight} px
                    </span>
                  )}
                  {activeImageResult && (
                    <span className="tabular-nums">
                      {activeImageResult.region_count} detected regions
                    </span>
                  )}
                </div>
              ) : null}
            </div>

            {uploadResult.files.length > 1 && (
              <div className="thumb-strip" role="tablist" aria-label="Uploaded photographs">
                {uploadResult.files.map((file, idx) => {
                  const isActive = activeUploadedFile?.file_id === file.file_id
                  const imgRes = analysisResult?.images.find((r) => r.file_id === file.file_id)
                  return (
                    <button
                      key={file.file_id}
                      type="button"
                      role="tab"
                      aria-selected={isActive}
                      className={`thumb-btn ${isActive ? 'thumb-btn-active' : ''}`}
                      onClick={() => {
                        setSelectedFileId(file.file_id)
                        clearSelection()
                      }}
                    >
                      <img
                        src={`${apiBaseUrl}/api/v1/inspections/${uploadResult.inspection_id}/files/${file.file_id}`}
                        alt=""
                        className="thumb-img"
                      />
                      <div className="thumb-label-wrap">
                        <span className="thumb-name">
                          {idx + 1}. {file.original_filename}
                        </span>
                        {imgRes && (
                          <span className="thumb-count">{imgRes.region_count} regions</span>
                        )}
                      </div>
                    </button>
                  )
                })}
              </div>
            )}
          </div>
        </section>

        <section className="findings-column" aria-label="Inspection findings">
          {analysisResult ? (
            <div className="findings-surface">
              {analysisResult.total_regions_detected === 0 && (
                <div className="inline-notice inline-notice-warning" role="status">
                  <span>
                    No readable text was detected in the uploaded photographs. Retake photographs
                    with sharper focus, even lighting, and legible declaration panels.
                  </span>
                </div>
              )}

              <div className="findings-summary-bar">
                <div className="summary-counts">
                  <span>
                    <strong>{analysisResult.compliance_summary.detected_count}</strong> detected
                  </span>
                  <span aria-hidden="true">&middot;</span>
                  <span>
                    <strong>{analysisResult.compliance_summary.potential_issue_count}</strong>{' '}
                    potential issue
                  </span>
                  <span aria-hidden="true">&middot;</span>
                  <span>
                    <strong>{analysisResult.compliance_summary.manual_verification_count}</strong>{' '}
                    manual review
                  </span>
                  <span aria-hidden="true">&middot;</span>
                  <span>
                    <strong>{analysisResult.compliance_summary.not_detected_count}</strong> not
                    detected
                  </span>
                </div>
                {reviewCount > 0 && (
                  <p className="summary-guidance">
                    {reviewCount} declaration check{reviewCount === 1 ? '' : 's'} require visual
                    review against the packaging photographs.
                  </p>
                )}
              </div>

              <div className="tabs-bar" role="tablist">
                <button
                  type="button"
                  role="tab"
                  aria-selected={activeTab === 'declarations'}
                  className={`tab-btn ${activeTab === 'declarations' ? 'tab-btn-active' : ''}`}
                  onClick={() => setActiveTab('declarations')}
                >
                  Declarations
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={activeTab === 'screening'}
                  className={`tab-btn ${activeTab === 'screening' ? 'tab-btn-active' : ''}`}
                  onClick={() => setActiveTab('screening')}
                >
                  Regulatory screening
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={activeTab === 'raw'}
                  className={`tab-btn ${activeTab === 'raw' ? 'tab-btn-active' : ''}`}
                  onClick={() => setActiveTab('raw')}
                >
                  Raw OCR text
                </button>
              </div>

              {activeTab === 'declarations' && (
                <div className="table-wrap">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th scope="col">Declaration</th>
                        <th scope="col">Detected value</th>
                        <th scope="col">Status</th>
                      </tr>
                    </thead>
                    <tbody>
                      {analysisResult.extracted_fields.map((field) => {
                        const rowKey = `field-${field.field_key}`
                        const hasEvidence = field.evidence.length > 0
                        const isActiveRow = activeEvidenceKey === rowKey
                        const sources = uniqueEvidenceSources(field.evidence)
                        return (
                          <tr
                            key={field.field_key}
                            className={`${hasEvidence ? 'row-interactive' : ''} ${isActiveRow ? 'row-active' : ''}`}
                            onClick={() => {
                              if (hasEvidence) {
                                focusEvidence(field.evidence, rowKey)
                              }
                            }}
                          >
                            <td className="col-label">
                              <span className="decl-name">{field.label}</span>
                              {sources.length > 0 && (
                                <div
                                  className="evidence-links"
                                  onClick={(e) => e.stopPropagation()}
                                >
                                  {sources.map((src) => (
                                    <button
                                      key={src.file_id}
                                      type="button"
                                      className="btn-evidence-link"
                                      onClick={() => focusEvidence(field.evidence, rowKey, src.file_id)}
                                    >
                                      {src.original_filename}
                                    </button>
                                  ))}
                                </div>
                              )}
                            </td>
                            <td className="col-value">
                              {field.value ? (
                                <div className="value-primary">{field.value}</div>
                              ) : (
                                <div className="value-missing">Not detected</div>
                              )}
                              {field.normalized_value && field.normalized_value !== field.value && (
                                <div className="value-normalized">
                                  Interpreted: {field.normalized_value}
                                </div>
                              )}
                              {field.notes && <div className="value-note">{field.notes}</div>}
                            </td>
                            <td className="col-status">
                              <span
                                className={`status-tag ${
                                  field.status === 'extracted'
                                    ? 'status-neutral-strong'
                                    : field.status === 'uncertain'
                                      ? 'status-warning'
                                      : 'status-neutral'
                                }`}
                              >
                                {field.status === 'extracted'
                                  ? 'Detected'
                                  : field.status === 'uncertain'
                                    ? 'Uncertain'
                                    : 'Not detected'}
                              </span>
                            </td>
                          </tr>
                        )
                      })}
                    </tbody>
                  </table>
                </div>
              )}

              {activeTab === 'screening' && (
                <div className="screening-section">
                  <div className="screening-toolbar">
                    <div className="filter-group" role="group" aria-label="Filter screening items">
                      <button
                        type="button"
                        className={`filter-btn ${screeningFilter === 'all' ? 'filter-btn-active' : ''}`}
                        onClick={() => setScreeningFilter('all')}
                      >
                        All checks ({analysisResult.compliance_results.length})
                      </button>
                      <button
                        type="button"
                        className={`filter-btn ${screeningFilter === 'attention' ? 'filter-btn-active' : ''}`}
                        onClick={() => setScreeningFilter('attention')}
                      >
                        Needs attention ({reviewCount})
                      </button>
                    </div>
                  </div>

                  {filteredRules.length === 0 ? (
                    <p className="empty-filter-note">No items require attention under this filter.</p>
                  ) : (
                    <ul className="screening-list">
                      {filteredRules.map((rule) => {
                        const rowKey = `rule-${rule.rule_id}`
                        const sources = uniqueEvidenceSources(rule.evidence)
                        const isActiveRule = activeEvidenceKey === rowKey
                        return (
                          <li
                            key={rule.rule_id}
                            className={`screening-item ${isActiveRule ? 'screening-item-active' : ''}`}
                          >
                            <div className="screening-item-top">
                              <h3 className="screening-title">{rule.title}</h3>
                              <span className={`status-tag ${complianceStatusClass(rule.status)}`}>
                                {displayComplianceStatus(rule.status)}
                              </span>
                            </div>
                            <p className="screening-finding">{rule.finding}</p>
                            <div className="screening-footer">
                              <span className="screening-source">{rule.regulatory_source}</span>
                              {sources.length > 0 && (
                                <div className="evidence-links">
                                  {sources.map((src) => (
                                    <button
                                      key={src.file_id}
                                      type="button"
                                      className="btn-evidence-link"
                                      onClick={() => focusEvidence(rule.evidence, rowKey, src.file_id)}
                                    >
                                      View on {src.original_filename}
                                    </button>
                                  ))}
                                </div>
                              )}
                            </div>
                          </li>
                        )
                      })}
                    </ul>
                  )}
                </div>
              )}

              {activeTab === 'raw' && (
                <div className="raw-ocr-section">
                  {activeImageResult && activeImageResult.text_regions.length > 0 ? (
                    <div className="table-wrap">
                      <table className="data-table">
                        <thead>
                          <tr>
                            <th scope="col">#</th>
                            <th scope="col">Detected text</th>
                            <th scope="col">OCR confidence</th>
                          </tr>
                        </thead>
                        <tbody>
                          {activeImageResult.text_regions.map((region, idx) => {
                            const isSelected =
                              selectedRegionId === region.region_id ||
                              highlightedPolygons.some((hp) => polygonMatches(hp, region.polygon))
                            return (
                              <tr
                                key={region.region_id}
                                className={`row-interactive ${isSelected ? 'row-active' : ''}`}
                                onClick={() => {
                                  setSelectedRegionId(region.region_id)
                                  setHighlightedPolygons([])
                                  setActiveEvidenceKey(null)
                                }}
                              >
                                <td className="tabular-nums col-index">{idx + 1}</td>
                                <td className="col-value">{region.text}</td>
                                <td className="tabular-nums col-status">
                                  {formatConfidence(region.confidence)}
                                </td>
                              </tr>
                            )
                          })}
                        </tbody>
                      </table>
                    </div>
                  ) : (
                    <p className="empty-filter-note">No text regions detected in this photograph.</p>
                  )}
                </div>
              )}

              <details className="details-disclosure">
                <summary className="settings-summary">Inspection details</summary>
                <div className="details-grid">
                  <div className="detail-item">
                    <span className="detail-label">Inspection ID</span>
                    <span className="detail-val detail-mono">{analysisResult.inspection_id}</span>
                  </div>
                  <div className="detail-item">
                    <span className="detail-label">Analyzed at (UTC)</span>
                    <span className="detail-val">
                      {new Date(analysisResult.analyzed_at).toLocaleString()}
                    </span>
                  </div>
                  <div className="detail-item">
                    <span className="detail-label">Detector setting</span>
                    <span className="detail-val">
                      {analysisResult.model_info.detector_mode === 'custom'
                        ? 'Fine-tuned detector'
                        : 'Standard detector'}{' '}
                      ({analysisResult.model_info.detector_model_name})
                    </span>
                  </div>
                  <div className="detail-item">
                    <span className="detail-label">Mean OCR recognition confidence</span>
                    <span className="detail-val tabular-nums">
                      {formatConfidence(analysisResult.mean_ocr_confidence)} (character-read certainty only)
                    </span>
                  </div>
                </div>

                {analysisByMode.pretrained && analysisByMode.custom && (
                  <p className="comparison-note">
                    Comparison: Standard detector found {analysisByMode.pretrained.total_regions_detected}{' '}
                    regions ({formatConfidence(analysisByMode.pretrained.mean_ocr_confidence)}), Fine-tuned
                    detector found {analysisByMode.custom.total_regions_detected} regions (
                    {formatConfidence(analysisByMode.custom.mean_ocr_confidence)}).
                  </p>
                )}

                <div className="details-model-switch">
                  {ocrStatus?.custom_model_available ? (
                    <button
                      type="button"
                      className="btn-secondary"
                      disabled={isBusy}
                      onClick={() => {
                        const nextMode =
                          analysisResult.model_info.detector_mode === 'pretrained'
                            ? 'custom'
                            : 'pretrained'
                        onSwitchDetectorMode(nextMode)
                      }}
                    >
                      {analysisByMode[
                        analysisResult.model_info.detector_mode === 'pretrained'
                          ? 'custom'
                          : 'pretrained'
                      ]
                        ? `View ${analysisResult.model_info.detector_mode === 'pretrained' ? 'fine-tuned' : 'standard'} detector result`
                        : `Run with ${analysisResult.model_info.detector_mode === 'pretrained' ? 'fine-tuned' : 'standard'} detector`}
                    </button>
                  ) : (
                    <span className="settings-note">
                      Fine-tuned detector is unavailable until trained model weights are installed.
                    </span>
                  )}
                </div>
              </details>

              <p className="legal-limitation-note">{analysisResult.compliance_summary.disclaimer}</p>
            </div>
          ) : (
            <div className="findings-surface findings-empty">
              <p className="empty-filter-note">
                {processingStage === 'analyzing'
                  ? 'Analysis is in progress. Results will appear once text reading completes.'
                  : 'Run analysis to review extracted declarations and regulatory screening checks.'}
              </p>
            </div>
          )}
        </section>
      </div>
    </div>
  )
}
