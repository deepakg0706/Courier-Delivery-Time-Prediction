import { useEffect, useState } from 'react'
import {
  AlertCircle,
  ArrowLeft,
  ArrowRight,
  CalendarClock,
  CheckCircle2,
  Clock3,
  Eye,
  LoaderCircle,
  Package,
  RefreshCw,
  Truck,
  X,
} from 'lucide-react'
import { ApiError, apiRequest } from '../lib/api'

type HistoryItem = {
  prediction_id: number
  shipment_id: number
  dataset: 'real_olist' | 'synthetic_india'
  courier_type: string
  pickup_city: string
  destination_city: string
  pickup_state: string
  destination_state: string
  pickup_datetime: string
  predicted_delivery_hours: number
  lower_interval_hours: number
  upper_interval_hours: number
  expected_delivery_datetime: string
  interval_coverage: number
  model_version: string
  created_at: string
}

type HistoryResponse = {
  items: HistoryItem[]
  total: number
  page: number
  page_size: number
  total_pages: number
}

function formatDate(value: string): string {
  const date = new Date(value)
  if (Number.isNaN(date.getTime())) return 'Not available'

  return new Intl.DateTimeFormat('en-IN', {
    dateStyle: 'medium',
    timeStyle: 'short',
  }).format(date)
}

function formatHours(hours: number): string {
  if (!Number.isFinite(hours)) return '—'
  return `${hours.toFixed(1)} hrs`
}

function datasetLabel(dataset: HistoryItem['dataset']): string {
  return dataset === 'synthetic_india'
    ? 'Synthetic India'
    : 'Real Olist Brazil'
}

export default function HistoryPage() {
  const [history, setHistory] = useState<HistoryResponse | null>(null)
  const [page, setPage] = useState(1)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [refreshKey, setRefreshKey] = useState(0)

  const [selected, setSelected] = useState<HistoryItem | null>(null)
  const [detailLoading, setDetailLoading] = useState(false)
  const [detailError, setDetailError] = useState('')

  useEffect(() => {
    let cancelled = false

    async function loadHistory() {
      setLoading(true)
      setError('')

      try {
        const result = await apiRequest<HistoryResponse>(
          `/predictions/history?page=${page}&page_size=10`,
        )

        if (!cancelled) {
          setHistory(result)
        }
      } catch (err) {
        if (!cancelled) {
          setError(
            err instanceof ApiError
              ? err.message
              : 'Unable to load prediction history.',
          )
        }
      } finally {
        if (!cancelled) setLoading(false)
      }
    }

    void loadHistory()

    return () => {
      cancelled = true
    }
  }, [page, refreshKey])

  async function openDetails(item: HistoryItem) {
    setSelected(item)
    setDetailLoading(true)
    setDetailError('')

    try {
      const result = await apiRequest<HistoryItem>(
        `/predictions/history/${item.prediction_id}`,
      )
      setSelected(result)
    } catch (err) {
      setDetailError(
        err instanceof ApiError
          ? err.message
          : 'Unable to load prediction details.',
      )
    } finally {
      setDetailLoading(false)
    }
  }

  const total = history?.total ?? 0
  const totalPages = history?.total_pages ?? 0
  const firstRecord = total === 0 ? 0 : (page - 1) * 10 + 1
  const lastRecord = Math.min(page * 10, total)

  return (
    <>
      <div className="history-page-heading">
        <div>
          <span className="history-eyebrow">SHIPMENT RECORDS</span>
          <h1>Prediction history</h1>
          <p>Review your saved delivery estimates and shipment details.</p>
        </div>

        <button
          type="button"
          className="history-refresh-button"
          onClick={() => setRefreshKey((value) => value + 1)}
          disabled={loading}
        >
          <RefreshCw size={16} className={loading ? 'history-spinning' : ''} />
          Refresh
        </button>
      </div>

      <section className="history-summary-grid">
        <article className="history-summary-card">
          <span className="history-summary-icon"><ClipboardIcon /></span>
          <div>
            <small>Total predictions</small>
            <strong>{loading && !history ? '—' : total}</strong>
          </div>
        </article>

        <article className="history-summary-card">
          <span className="history-summary-icon"><Clock3 size={19} /></span>
          <div>
            <small>Records on this page</small>
            <strong>{history?.items.length ?? 0}</strong>
          </div>
        </article>

        <article className="history-summary-card">
          <span className="history-summary-icon"><Truck size={19} /></span>
          <div>
            <small>Current page</small>
            <strong>{totalPages === 0 ? '0 / 0' : `${page} / ${totalPages}`}</strong>
          </div>
        </article>
      </section>

      <section className="content-card history-list-card">
        <div className="history-list-heading">
          <div>
            <h2>Saved predictions</h2>
            <p>Your records are private to your account.</p>
          </div>
          {history && (
            <span className="history-record-count">
              {total} {total === 1 ? 'record' : 'records'}
            </span>
          )}
        </div>

        {loading && (
          <div className="history-state">
            <LoaderCircle size={25} className="history-spinning" />
            <strong>Loading your predictions...</strong>
            <span>Retrieving your saved shipment records.</span>
          </div>
        )}

        {!loading && error && (
          <div className="history-state history-state-error" role="alert">
            <AlertCircle size={27} />
            <strong>Unable to load history</strong>
            <span>{error}</span>
            <button
              type="button"
              className="history-secondary-button"
              onClick={() => setRefreshKey((value) => value + 1)}
            >
              Try again
            </button>
          </div>
        )}

        {!loading && !error && history && history.items.length === 0 && (
          <div className="history-state">
            <Package size={30} />
            <strong>No predictions yet</strong>
            <span>Your saved delivery predictions will appear here.</span>
            <a href="/predict" className="history-primary-link">
              Create your first prediction
            </a>
          </div>
        )}

        {!loading && !error && history && history.items.length > 0 && (
          <div className="history-record-list">
            {history.items.map((item) => (
              <article className="history-record" key={item.prediction_id}>
                <div className="history-record-top">
                  <div className="history-record-id">
                    <span className="history-record-icon"><Package size={18} /></span>
                    <div>
                      <strong>Prediction #{item.prediction_id}</strong>
                      <small>Shipment #{item.shipment_id}</small>
                    </div>
                  </div>

                  <span className="history-dataset-tag">
                    {datasetLabel(item.dataset)}
                  </span>
                </div>

                <div className="history-route">
                  <div>
                    <small>Pickup</small>
                    <strong>{item.pickup_city}, {item.pickup_state}</strong>
                  </div>
                  <ArrowRight size={17} />
                  <div>
                    <small>Destination</small>
                    <strong>{item.destination_city}, {item.destination_state}</strong>
                  </div>
                </div>

                <div className="history-record-stats">
                  <div>
                    <small>Estimated duration</small>
                    <strong>{formatHours(item.predicted_delivery_hours)}</strong>
                  </div>
                  <div>
                    <small>Prediction interval</small>
                    <strong>
                      {item.lower_interval_hours.toFixed(1)}–{item.upper_interval_hours.toFixed(1)} hrs
                    </strong>
                  </div>
                  <div>
                    <small>Courier type</small>
                    <strong>{item.courier_type}</strong>
                  </div>
                  <div>
                    <small>Created</small>
                    <strong>{formatDate(item.created_at)}</strong>
                  </div>
                </div>

                <div className="history-record-footer">
                  <span>
                    <CheckCircle2 size={14} />
                    Model {item.model_version}
                  </span>
                  <button
                    type="button"
                    className="history-view-button"
                    onClick={() => void openDetails(item)}
                  >
                    <Eye size={15} />
                    View details
                  </button>
                </div>
              </article>
            ))}
          </div>
        )}

        {!loading && !error && history && totalPages > 0 && (
          <div className="history-pagination">
            <span>
              Showing {firstRecord}–{lastRecord} of {total}
            </span>
            <div>
              <button
                type="button"
                className="history-page-button"
                disabled={page <= 1}
                onClick={() => setPage((value) => Math.max(1, value - 1))}
              >
                <ArrowLeft size={15} />
                Previous
              </button>
              <span className="history-page-number">
                {page} / {totalPages}
              </span>
              <button
                type="button"
                className="history-page-button"
                disabled={page >= totalPages}
                onClick={() => setPage((value) => Math.min(totalPages, value + 1))}
              >
                Next
                <ArrowRight size={15} />
              </button>
            </div>
          </div>
        )}
      </section>

      {selected && (
        <div
          className="history-modal-backdrop"
          role="presentation"
          onMouseDown={(event) => {
            if (event.target === event.currentTarget) setSelected(null)
          }}
        >
          <section
            className="history-detail-modal"
            role="dialog"
            aria-modal="true"
            aria-labelledby="history-detail-title"
          >
            <div className="history-modal-header">
              <div>
                <span className="history-eyebrow">SAVED RESULT</span>
                <h2 id="history-detail-title">
                  Prediction #{selected.prediction_id}
                </h2>
                <p>Shipment #{selected.shipment_id}</p>
              </div>
              <button
                type="button"
                className="history-modal-close"
                aria-label="Close details"
                onClick={() => setSelected(null)}
              >
                <X size={19} />
              </button>
            </div>

            {detailLoading ? (
              <div className="history-detail-loading">
                <LoaderCircle size={24} className="history-spinning" />
                Loading full prediction details...
              </div>
            ) : detailError ? (
              <div className="history-detail-error" role="alert">
                <AlertCircle size={18} />
                {detailError}
              </div>
            ) : (
              <>
                <div className="history-detail-highlight">
                  <Clock3 size={22} />
                  <div>
                    <small>Predicted delivery duration</small>
                    <strong>{formatHours(selected.predicted_delivery_hours)}</strong>
                    <span>
                      Approximately {(selected.predicted_delivery_hours / 24).toFixed(1)} days
                    </span>
                  </div>
                </div>

                <div className="history-detail-grid">
                  <div>
                    <small>Pickup location</small>
                    <strong>{selected.pickup_city}, {selected.pickup_state}</strong>
                  </div>
                  <div>
                    <small>Destination</small>
                    <strong>{selected.destination_city}, {selected.destination_state}</strong>
                  </div>
                  <div>
                    <small>Courier type</small>
                    <strong>{selected.courier_type}</strong>
                  </div>
                  <div>
                    <small>Dataset</small>
                    <strong>{datasetLabel(selected.dataset)}</strong>
                  </div>
                  <div>
                    <small>Pickup date and time</small>
                    <strong>{formatDate(selected.pickup_datetime)}</strong>
                  </div>
                  <div>
                    <small>Expected delivery</small>
                    <strong>{formatDate(selected.expected_delivery_datetime)}</strong>
                  </div>
                  <div>
                    <small>Lower interval</small>
                    <strong>{formatHours(selected.lower_interval_hours)}</strong>
                  </div>
                  <div>
                    <small>Upper interval</small>
                    <strong>{formatHours(selected.upper_interval_hours)}</strong>
                  </div>
                  <div>
                    <small>Target coverage</small>
                    <strong>{Math.round(selected.interval_coverage * 100)}%</strong>
                  </div>
                  <div>
                    <small>Model version</small>
                    <strong>{selected.model_version}</strong>
                  </div>
                  <div>
                    <small>Record created</small>
                    <strong>{formatDate(selected.created_at)}</strong>
                  </div>
                </div>

                <div className="history-detail-note">
                  <AlertCircle size={16} />
                  The prediction interval describes model uncertainty. It is not a
                  guaranteed delivery window.
                </div>
              </>
            )}
          </section>
        </div>
      )}
    </>
  )
}

function ClipboardIcon() {
  return <CalendarClock size={19} />
}
