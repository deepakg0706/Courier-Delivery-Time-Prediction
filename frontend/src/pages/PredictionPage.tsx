import {
  AlertCircle,
  CalendarClock,
  CheckCircle2,
  Clock3,
  LoaderCircle,
  MapPin,
  Package,
  Route,
  Truck,
} from 'lucide-react'
import { useEffect, useState, type FormEvent } from 'react'
import { ApiError, apiRequest } from '../lib/api'

type DatasetSource = 'synthetic_india' | 'real_olist'

interface CourierType {
  courier_type_id: number
  name: string
  description: string | null
}

interface PredictionResult {
  prediction_id: number
  shipment_id: number
  dataset: DatasetSource
  model_version: string
  predicted_delivery_hours: number
  lower_interval_hours: number
  upper_interval_hours: number
  expected_delivery_datetime: string
  interval_coverage: number
  interval_method: string
  prediction_target: string
  prediction_scenario: string
  limitations: string[]
}

interface PredictionForm {
  dataset: DatasetSource
  courier_type_id: string
  pickup_city: string
  destination_city: string
  pickup_state: string
  destination_state: string
  item_count: string
  package_weight_kg: string
  package_volume_cm3: string
  purchase_to_carrier_hours: string
  distance_km: string
  pickup_datetime: string
}

function getLocalDateTimeValue(): string {
  const now = new Date()
  const local = new Date(now.getTime() - now.getTimezoneOffset() * 60000)
  return local.toISOString().slice(0, 16)
}

function optionalNumber(value: string): number | null {
  if (!value.trim()) return null
  return Number(value)
}


function formatDate(value: string): string {
  return new Intl.DateTimeFormat(undefined, {
    dateStyle: 'full',
    timeStyle: 'short',
  }).format(new Date(value))
}

export default function PredictionPage() {
  const [courierTypes, setCourierTypes] = useState<CourierType[]>([])
  const [loadingCouriers, setLoadingCouriers] = useState(true)
  const [courierError, setCourierError] = useState('')

  const [form, setForm] = useState<PredictionForm>({
    dataset: 'synthetic_india',
    courier_type_id: '',
    pickup_city: '',
    destination_city: '',
    pickup_state: '',
    destination_state: '',
    item_count: '1',
    package_weight_kg: '',
    package_volume_cm3: '',
    purchase_to_carrier_hours: '',
    distance_km: '',
    pickup_datetime: getLocalDateTimeValue(),
  })

  const [result, setResult] = useState<PredictionResult | null>(null)
  const [error, setError] = useState('')
  const [isSubmitting, setIsSubmitting] = useState(false)

  useEffect(() => {
    let active = true

    async function loadCourierTypes() {
      setLoadingCouriers(true)
      setCourierError('')

      try {
        const data = await apiRequest<CourierType[]>(
          '/predictions/courier-types',
        )

        if (!active) return

        setCourierTypes(data)

        if (data.length > 0) {
          setForm((current) => ({
            ...current,
            courier_type_id: String(data[0].courier_type_id),
          }))
        }
      } catch (loadError) {
        if (!active) return

        setCourierError(
          loadError instanceof ApiError
            ? loadError.message
            : 'Unable to load courier types.',
        )
      } finally {
        if (active) setLoadingCouriers(false)
      }
    }

    void loadCourierTypes()

    return () => {
      active = false
    }
  }, [])

  function updateField<K extends keyof PredictionForm>(
    field: K,
    value: PredictionForm[K],
  ) {
    setForm((current) => ({ ...current, [field]: value }))
  }

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    setError('')
    setResult(null)

    if (!form.courier_type_id) {
      setError('Please select an available courier type.')
      return
    }

    if (!form.pickup_datetime) {
      setError('Please select the pickup date and time.')
      return
    }

    const pickupDate = new Date(form.pickup_datetime)

    if (Number.isNaN(pickupDate.getTime())) {
      setError('Please enter a valid pickup date and time.')
      return
    }

    const itemCount = Number(form.item_count)

    if (!Number.isInteger(itemCount) || itemCount <= 0) {
      setError('Item count must be a positive whole number.')
      return
    }

    const weight = optionalNumber(form.package_weight_kg)
    const volume = optionalNumber(form.package_volume_cm3)
    const purchaseHours = optionalNumber(form.purchase_to_carrier_hours)
    const distance = optionalNumber(form.distance_km)

    if (weight !== null && (!Number.isFinite(weight) || weight < 0)) {
      setError('Package weight must be zero or greater.')
      return
    }

    if (volume !== null && (!Number.isFinite(volume) || volume <= 0)) {
      setError('Package volume must be greater than zero.')
      return
    }

    if (
      purchaseHours !== null &&
      (!Number.isFinite(purchaseHours) || purchaseHours < 0)
    ) {
      setError('Purchase-to-carrier time must be zero or greater.')
      return
    }

    if (distance !== null && (!Number.isFinite(distance) || distance < 0)) {
      setError('Distance must be zero or greater.')
      return
    }

    setIsSubmitting(true)

    try {
      const payload = {
        dataset: form.dataset,
        courier_type_id: Number(form.courier_type_id),
        pickup_city: form.pickup_city.trim(),
        destination_city: form.destination_city.trim(),
        pickup_state: form.pickup_state.trim(),
        destination_state: form.destination_state.trim(),
        item_count: itemCount,
        package_weight_kg: weight,
        package_volume_cm3: volume,
        purchase_to_carrier_hours: purchaseHours,
        distance_km: distance,
        // Convert the local datetime input into a timezone-aware ISO timestamp.
        pickup_datetime: pickupDate.toISOString(),
      }

      const prediction = await apiRequest<PredictionResult>(
        '/predictions/estimate',
        {
          method: 'POST',
          body: JSON.stringify(payload),
        },
      )

      setResult(prediction)
    } catch (submitError) {
      setError(
        submitError instanceof ApiError
          ? submitError.message
          : 'Unable to generate the prediction. Please try again.',
      )
    } finally {
      setIsSubmitting(false)
    }
  }

  return (
    <>
      <div className="page-heading">
        <div>
          <div className="eyebrow">MACHINE LEARNING</div>
          <h2>New delivery prediction</h2>
          <p>
            Enter shipment details to estimate its delivery duration using
            the selected machine learning model.
          </p>
        </div>
      </div>

      <div className="prediction-layout">
        <section className="content-card prediction-form-card">
          <div className="prediction-card-heading">
            <div className="prediction-heading-icon">
              <Truck size={21} />
            </div>
            <div>
              <h3>Shipment information</h3>
              <p>Fields marked with * are required.</p>
            </div>
          </div>

          <form className="prediction-form" onSubmit={handleSubmit}>
            <div className="prediction-section-title">
              <span>01</span>
              Model and courier
            </div>

            <div className="prediction-field">
              <label htmlFor="dataset">Dataset / model *</label>
              <select
                id="dataset"
                value={form.dataset}
                onChange={(event) => {
                  updateField('dataset', event.target.value as DatasetSource)
                  setResult(null)
                }}
                required
              >
                <option value="synthetic_india">
                  Synthetic India · v1.0.0
                </option>
                <option value="real_olist">
                  Real Olist Brazil · v1.0.0
                </option>
              </select>
              <small>
                {form.dataset === 'synthetic_india'
                  ? 'Uses simulated Indian delivery scenarios. This is synthetic training data, not measured courier performance.'
                  : 'Uses historical Brazilian Olist e-commerce deliveries from 2016–2018. Use Brazil-related shipment inputs.'}
              </small>
            </div>

            <div className="prediction-field">
              <label htmlFor="courier_type_id">Courier service *</label>
              <select
                id="courier_type_id"
                value={form.courier_type_id}
                onChange={(event) =>
                  updateField('courier_type_id', event.target.value)
                }
                disabled={loadingCouriers || courierTypes.length === 0}
                required
              >
                <option value="">
                  {loadingCouriers
                    ? 'Loading courier services...'
                    : 'Select courier service'}
                </option>
                {courierTypes.map((courier) => (
                  <option
                    key={courier.courier_type_id}
                    value={courier.courier_type_id}
                  >
                    {courier.name}
                  </option>
                ))}
              </select>
              {courierTypes.length > 0 && (
                <small>
                  {courierTypes.find(
                    (item) =>
                      String(item.courier_type_id) === form.courier_type_id,
                  )?.description ?? 'Select the required courier service.'}
                </small>
              )}
              {courierError && (
                <small className="prediction-inline-error">
                  {courierError}
                </small>
              )}
            </div>

            <div className="prediction-section-title">
              <span>02</span>
              Delivery route
            </div>

            <div className="prediction-field-grid">
              <div className="prediction-field">
                <label htmlFor="pickup_city">Pickup city *</label>
                <input
                  id="pickup_city"
                  value={form.pickup_city}
                  onChange={(event) =>
                    updateField('pickup_city', event.target.value)
                  }
                  placeholder={
                    form.dataset === 'synthetic_india'
                      ? 'e.g. Chennai'
                      : 'e.g. São Paulo'
                  }
                  maxLength={120}
                  required
                />
              </div>

              <div className="prediction-field">
                <label htmlFor="pickup_state">Pickup state *</label>
                <input
                  id="pickup_state"
                  value={form.pickup_state}
                  onChange={(event) =>
                    updateField('pickup_state', event.target.value)
                  }
                  placeholder={
                    form.dataset === 'synthetic_india'
                      ? 'e.g. Tamil Nadu'
                      : 'e.g. São Paulo'
                  }
                  maxLength={120}
                  required
                />
              </div>

              <div className="prediction-field">
                <label htmlFor="destination_city">Destination city *</label>
                <input
                  id="destination_city"
                  value={form.destination_city}
                  onChange={(event) =>
                    updateField('destination_city', event.target.value)
                  }
                  placeholder={
                    form.dataset === 'synthetic_india'
                      ? 'e.g. Coimbatore'
                      : 'e.g. Rio de Janeiro'
                  }
                  maxLength={120}
                  required
                />
              </div>

              <div className="prediction-field">
                <label htmlFor="destination_state">
                  Destination state *
                </label>
                <input
                  id="destination_state"
                  value={form.destination_state}
                  onChange={(event) =>
                    updateField('destination_state', event.target.value)
                  }
                  placeholder={
                    form.dataset === 'synthetic_india'
                      ? 'e.g. Tamil Nadu'
                      : 'e.g. Rio de Janeiro'
                  }
                  maxLength={120}
                  required
                />
              </div>
            </div>

            <div className="prediction-section-title">
              <span>03</span>
              Package details
            </div>

            <div className="prediction-field-grid">
              <div className="prediction-field">
                <label htmlFor="item_count">Number of items *</label>
                <input
                  id="item_count"
                  type="number"
                  min="1"
                  step="1"
                  value={form.item_count}
                  onChange={(event) =>
                    updateField('item_count', event.target.value)
                  }
                  required
                />
              </div>

              <div className="prediction-field">
                <label htmlFor="package_weight_kg">
                  Package weight (kg)
                </label>
                <input
                  id="package_weight_kg"
                  type="number"
                  min="0"
                  step="any"
                  value={form.package_weight_kg}
                  onChange={(event) =>
                    updateField('package_weight_kg', event.target.value)
                  }
                  placeholder="Optional"
                />
              </div>

              <div className="prediction-field">
                <label htmlFor="package_volume_cm3">
                  Package volume (cm³)
                </label>
                <input
                  id="package_volume_cm3"
                  type="number"
                  min="0.001"
                  step="any"
                  value={form.package_volume_cm3}
                  onChange={(event) =>
                    updateField('package_volume_cm3', event.target.value)
                  }
                  placeholder="Optional"
                />
              </div>

              <div className="prediction-field">
                <label htmlFor="distance_km">Route distance (km)</label>
                <input
                  id="distance_km"
                  type="number"
                  min="0"
                  step="any"
                  value={form.distance_km}
                  onChange={(event) =>
                    updateField('distance_km', event.target.value)
                  }
                  placeholder="Optional"
                />
              </div>

              <div className="prediction-field prediction-field-full">
                <label htmlFor="purchase_to_carrier_hours">
                  Purchase to carrier handover (hours)
                </label>
                <input
                  id="purchase_to_carrier_hours"
                  type="number"
                  min="0"
                  step="any"
                  value={form.purchase_to_carrier_hours}
                  onChange={(event) =>
                    updateField('purchase_to_carrier_hours', event.target.value)
                  }
                  placeholder="Optional"
                />
                <small>
                  Time between order purchase and carrier handover, if known.
                </small>
              </div>
            </div>

            <div className="prediction-section-title">
              <span>04</span>
              Pickup schedule
            </div>

            <div className="prediction-field">
              <label htmlFor="pickup_datetime">Pickup date and time *</label>
              <input
                id="pickup_datetime"
                type="datetime-local"
                value={form.pickup_datetime}
                onChange={(event) =>
                  updateField('pickup_datetime', event.target.value)
                }
                required
              />
              <small>
                Your local date and time will be converted to a timezone-aware
                timestamp before submission.
              </small>
            </div>

            {error && (
              <div className="prediction-error" role="alert">
                <AlertCircle size={18} />
                <span>{error}</span>
              </div>
            )}

            <button
              className="prediction-submit"
              type="submit"
              disabled={isSubmitting || loadingCouriers || courierTypes.length === 0}
            >
              {isSubmitting ? (
                <>
                  <LoaderCircle size={18} className="prediction-spinner" />
                  Generating prediction...
                </>
              ) : (
                <>
                  <Truck size={18} />
                  Generate delivery prediction
                </>
              )}
            </button>
          </form>
        </section>

        <aside className="prediction-side-column">
          <section className="content-card prediction-info-card">
            <div className="prediction-side-icon">
              <Package size={21} />
            </div>
            <h3>How prediction works</h3>
            <p>
              Your shipment information is sent securely to the backend.
              The selected model estimates delivery duration and calculates
              a prediction interval.
            </p>
            <div className="prediction-info-row">
              <MapPin size={16} />
              <span>Pickup and destination details</span>
            </div>
            <div className="prediction-info-row">
              <Package size={16} />
              <span>Package and shipment characteristics</span>
            </div>
            <div className="prediction-info-row">
              <CalendarClock size={16} />
              <span>Pickup date and time</span>
            </div>
            <div className="prediction-info-row">
              <Route size={16} />
              <span>Model-based delivery estimate</span>
            </div>
          </section>

          <section className="prediction-notice">
            <AlertCircle size={18} />
            <div>
              <strong>Important dataset limitation</strong>
              <p>
                The India model uses synthetic data. The Olist model uses
                historical Brazilian e-commerce data. Neither result should
                be treated as a guaranteed delivery commitment.
              </p>
            </div>
          </section>
        </aside>
      </div>

      {result && (
        <section className="content-card prediction-result-card" aria-live="polite">
          <div className="prediction-result-header">
            <div>
              <div className="prediction-success-label">
                <CheckCircle2 size={17} />
                PREDICTION GENERATED AND SAVED
              </div>
              <h3>Estimated delivery time</h3>
              <p>
                Prediction #{result.prediction_id} · Shipment #{result.shipment_id}
              </p>
            </div>
            <span className="prediction-model-tag">
              Model {result.model_version}
            </span>
          </div>

          <div className="prediction-result-main">
            <div className="prediction-result-number">
              <Clock3 size={22} />
              <strong>
                {result.predicted_delivery_hours.toFixed(1)}
                <span> hours</span>
              </strong>
              <small>
                Approximately {(result.predicted_delivery_hours / 24).toFixed(1)} days
              </small>
            </div>

            <div className="prediction-result-date">
              <CalendarClock size={21} />
              <div>
                <span>Expected delivery date</span>
                <strong>{formatDate(result.expected_delivery_datetime)}</strong>
              </div>
            </div>
          </div>

          <div className="prediction-interval">
            <div className="prediction-interval-heading">
              <div>
                <strong>Prediction interval</strong>
                <span>
                  {Math.round(result.interval_coverage * 100)}% target coverage
                </span>
              </div>
              <span className="prediction-interval-range">
                {result.lower_interval_hours.toFixed(1)} – {result.upper_interval_hours.toFixed(1)} hours
              </span>
            </div>
            <div className="prediction-interval-track">
              <div className="prediction-interval-fill" />
            </div>
            <small>
              This interval represents model uncertainty; it is not a guaranteed
              earliest or latest delivery time.
            </small>
          </div>

          <div className="prediction-result-meta">
            <div>
              <span>Dataset</span>
              <strong>
                {result.dataset === 'synthetic_india'
                  ? 'Synthetic India'
                  : 'Real Olist Brazil'}
              </strong>
            </div>
            <div>
              <span>Prediction method</span>
              <strong>{result.interval_method}</strong>
            </div>
            <div>
              <span>Prediction target</span>
              <strong>{result.prediction_target}</strong>
            </div>
            <div>
              <span>Scenario</span>
              <strong>{result.prediction_scenario}</strong>
            </div>
          </div>

          {result.limitations.length > 0 && (
            <div className="prediction-limitations">
              <strong>Model limitations and notes</strong>
              <ul>
                {result.limitations.map((limitation, index) => (
                  <li key={`${index}-${limitation}`}>{limitation}</li>
                ))}
              </ul>
            </div>
          )}
        </section>
      )}
    </>
  )
}
