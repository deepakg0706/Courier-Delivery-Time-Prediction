import { useEffect, useState } from 'react'
import {
  Activity,
  AlertCircle,
  ArrowRight,
  Clock3,
  MapPin,
  Package,
  RefreshCw,
  Truck,
} from 'lucide-react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { NavLink } from 'react-router-dom'
import { ApiError, apiRequest } from '../lib/api'

type DatasetItem = {
  dataset: string
  count: number
}

type CourierItem = {
  courier_type: string
  count: number
}

type RecentPrediction = {
  prediction_id: number
  shipment_id: number
  dataset: string
  courier_type: string
  pickup_city: string
  destination_city: string
  predicted_delivery_hours: number
  expected_delivery_datetime: string
  created_at: string
  model_version: string
}

type DashboardData = {
  total_predictions: number
  average_delivery_hours: number | null
  active_shipments: number
  unique_locations: number
  dataset_distribution: DatasetItem[]
  courier_distribution: CourierItem[]
  recent_predictions: RecentPrediction[]
}

function formatHours(value: number | null): string {
  return value === null ? '—' : `${value.toFixed(1)} hrs`
}

function formatDate(value: string): string {
  const date = new Date(value)
  if (Number.isNaN(date.getTime())) return '—'

  return new Intl.DateTimeFormat('en-IN', {
    day: 'numeric',
    month: 'short',
    year: 'numeric',
    hour: 'numeric',
    minute: '2-digit',
  }).format(date)
}

function datasetName(value: string): string {
  return value === 'synthetic_india'
    ? 'Synthetic India'
    : 'Real Olist Brazil'
}

export default function DashboardPage() {
  const [data, setData] = useState<DashboardData | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [refreshKey, setRefreshKey] = useState(0)

  useEffect(() => {
    let cancelled = false

    async function loadDashboard() {
      setLoading(true)
      setError('')

      try {
        const result = await apiRequest<DashboardData>(
          '/analytics/overview',
        )

        if (!cancelled) setData(result)
      } catch (err) {
        if (!cancelled) {
          setError(
            err instanceof ApiError
              ? err.message
              : 'Unable to load dashboard analytics.',
          )
        }
      } finally {
        if (!cancelled) setLoading(false)
      }
    }

    void loadDashboard()

    return () => {
      cancelled = true
    }
  }, [refreshKey])

  const stats = [
    {
      title: 'Total predictions',
      value: data?.total_predictions.toLocaleString('en-IN') ?? '—',
      note: 'Saved to your account',
      icon: Activity,
    },
    {
      title: 'Average delivery time',
      value: formatHours(data?.average_delivery_hours ?? null),
      note: 'Across your predictions',
      icon: Clock3,
    },
    {
      title: 'Active shipments',
      value: data?.active_shipments.toLocaleString('en-IN') ?? '—',
      note: 'Created or in transit',
      icon: Package,
    },
    {
      title: 'Delivery locations',
      value: data?.unique_locations.toLocaleString('en-IN') ?? '—',
      note: 'Unique pickup and destination cities',
      icon: MapPin,
    },
  ]

  return (
    <>
      <div className="dashboard-live-heading">
        <div>
          <span className="dashboard-live-eyebrow">OVERVIEW</span>
          <h2>Delivery intelligence dashboard</h2>
          <p>Monitor your saved delivery predictions and model activity.</p>
        </div>
        <button
          type="button"
          className="dashboard-refresh"
          onClick={() => setRefreshKey((value) => value + 1)}
          disabled={loading}
        >
          <RefreshCw size={15} />
          Refresh
        </button>
      </div>

      <section className="welcome-banner">
        <div className="welcome-content">
          <div className="welcome-label">
            <Activity size={16} />
            INTELLIGENT DELIVERY ESTIMATION
          </div>
          <h3>Predict smarter. Deliver better.</h3>
          <p>
            Estimate delivery durations using machine learning models
            trained on real-world and synthetic delivery datasets.
          </p>
          <NavLink to="/predict" className="primary-button">
            Create a prediction <ArrowRight size={17} />
          </NavLink>
        </div>
        <div className="welcome-illustration">
          <div className="illustration-circle">
            <Truck size={74} strokeWidth={1.2} />
          </div>
          <div className="floating-package"><Package size={25} /></div>
          <div className="floating-clock"><Clock3 size={23} /></div>
        </div>
      </section>

      {error && (
        <div className="dashboard-error" role="alert">
          <AlertCircle size={19} />
          <span>{error}</span>
          <button
            type="button"
            onClick={() => setRefreshKey((value) => value + 1)}
          >
            Retry
          </button>
        </div>
      )}

      <div className="section-heading dashboard-section-heading">
        <div>
          <h3>Platform overview</h3>
          <p>
            {loading
              ? 'Loading your account analytics...'
              : 'Statistics calculated from your saved prediction records.'}
          </p>
        </div>
        <span className="dashboard-live-status">
          <span /> ACCOUNT DATA
        </span>
      </div>

      <section className="stat-grid">
        {stats.map((stat) => {
          const Icon = stat.icon
          return (
            <article className="stat-card" key={stat.title}>
              <div className="stat-top">
                <span>{stat.title}</span>
                <div className="stat-icon"><Icon size={19} /></div>
              </div>
              <div className="stat-value">
                {loading ? '...' : stat.value}
              </div>
              <div className="stat-note">{stat.note}</div>
            </article>
          )
        })}
      </section>

      <section className="dashboard-chart-grid">
        <article className="content-card dashboard-chart-card">
          <div className="card-heading">
            <div>
              <h3>Dataset distribution</h3>
              <p>Predictions by selected dataset</p>
            </div>
          </div>
          {loading ? (
            <div className="dashboard-chart-empty">Loading chart...</div>
          ) : data && data.dataset_distribution.length > 0 ? (
            <div className="dashboard-chart">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={data.dataset_distribution.map((item) => ({
                    name: datasetName(item.dataset),
                    predictions: item.count,
                  }))}
                  margin={{ top: 10, right: 10, left: -18, bottom: 5 }}
                >
                  <CartesianGrid strokeDasharray="3 3" vertical={false} />
                  <XAxis dataKey="name" tick={{ fontSize: 10 }} />
                  <YAxis allowDecimals={false} tick={{ fontSize: 10 }} />
                  <Tooltip />
                  <Bar
                    dataKey="predictions"
                    name="Predictions"
                    fill="#477bd0"
                    radius={[5, 5, 0, 0]}
                  />
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="dashboard-chart-empty">
              No prediction data available yet.
            </div>
          )}
        </article>

        <article className="content-card dashboard-chart-card">
          <div className="card-heading">
            <div>
              <h3>Courier type distribution</h3>
              <p>Predictions by courier service</p>
            </div>
          </div>
          {loading ? (
            <div className="dashboard-chart-empty">Loading chart...</div>
          ) : data && data.courier_distribution.length > 0 ? (
            <div className="dashboard-chart">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={data.courier_distribution.map((item) => ({
                    name: item.courier_type,
                    predictions: item.count,
                  }))}
                  margin={{ top: 10, right: 10, left: -18, bottom: 5 }}
                >
                  <CartesianGrid strokeDasharray="3 3" vertical={false} />
                  <XAxis dataKey="name" tick={{ fontSize: 10 }} />
                  <YAxis allowDecimals={false} tick={{ fontSize: 10 }} />
                  <Tooltip />
                  <Bar
                    dataKey="predictions"
                    name="Predictions"
                    fill="#18a477"
                    radius={[5, 5, 0, 0]}
                  />
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="dashboard-chart-empty">
              No courier distribution data available yet.
            </div>
          )}
        </article>
      </section>

      <section className="bottom-grid dashboard-bottom-grid">
        <article className="content-card">
          <div className="card-heading">
            <div>
              <h3>Recent predictions</h3>
              <p>Your five latest saved delivery estimates</p>
            </div>
            <NavLink to="/history" className="text-link">
              View history <ArrowRight size={16} />
            </NavLink>
          </div>

          {loading ? (
            <div className="dashboard-recent-empty">Loading recent predictions...</div>
          ) : data && data.recent_predictions.length > 0 ? (
            <div className="dashboard-recent-list">
              {data.recent_predictions.map((item) => (
                <div className="dashboard-recent-item" key={item.prediction_id}>
                  <div className="dashboard-recent-icon">
                    <Package size={18} />
                  </div>
                  <div className="dashboard-recent-main">
                    <strong>
                      {item.pickup_city} <ArrowRight size={12} /> {item.destination_city}
                    </strong>
                    <span>
                      #{item.prediction_id} · {item.courier_type} · {datasetName(item.dataset)}
                    </span>
                    <small>{formatDate(item.created_at)}</small>
                  </div>
                  <div className="dashboard-recent-duration">
                    <strong>{formatHours(item.predicted_delivery_hours)}</strong>
                    <small>Estimated</small>
                  </div>
                </div>
              ))}
            </div>
          ) : (
            <div className="dashboard-recent-empty">
              <Package size={27} />
              <strong>No predictions yet</strong>
              <span>Create your first delivery prediction to see activity here.</span>
              <NavLink to="/predict" className="secondary-button">
                Create prediction
              </NavLink>
            </div>
          )}
        </article>

        <article className="content-card model-card">
          <div className="card-heading">
            <div>
              <h3>ML model registry</h3>
              <p>Available prediction models</p>
            </div>
            <Activity size={20} className="muted-icon" />
          </div>
          <div className="model-item">
            <div className="model-symbol">BR</div>
            <div className="model-info">
              <strong>Real Olist dataset</strong>
              <span>Brazilian e-commerce deliveries</span>
            </div>
            <span className="model-version">v1.0.0</span>
          </div>
          <div className="model-item">
            <div className="model-symbol model-symbol-alt">IN</div>
            <div className="model-info">
              <strong>Synthetic India dataset</strong>
              <span>Simulated Indian delivery scenarios</span>
            </div>
            <span className="model-version">v1.0.0</span>
          </div>
          <p className="model-disclaimer">
            Model estimates are experimental. Dataset assumptions and
            prediction intervals should be considered when interpreting results.
          </p>
        </article>
      </section>
    </>
  )
}
