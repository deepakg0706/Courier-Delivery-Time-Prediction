const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL ??
  'http://127.0.0.1:8000/api/v1'

export class ApiError extends Error {
  status: number
  details: unknown

  constructor(message: string, status: number, details?: unknown) {
    super(message)
    this.name = 'ApiError'
    this.status = status
    this.details = details
  }
}

function getErrorMessage(result: unknown, status: number): string {
  if (
    typeof result === 'object' &&
    result !== null &&
    'detail' in result
  ) {
    const detail = result.detail

    if (typeof detail === 'string') {
      return detail
    }

    if (Array.isArray(detail)) {
      const messages = detail.map((item: unknown) => {
        if (typeof item === 'string') {
          return item
        }

        if (typeof item === 'object' && item !== null) {
          const error = item as {
            loc?: unknown[]
            msg?: string
          }

          const location = Array.isArray(error.loc)
            ? error.loc
                .filter((part) => part !== 'body')
                .join(' → ')
            : ''

          const message = error.msg ?? 'Invalid value'

          return location
            ? `${location}: ${message}`
            : message
        }

        return String(item)
      })

      return messages.join('; ')
    }

    if (detail !== undefined && detail !== null) {
      return JSON.stringify(detail)
    }
  }

  return `API request failed with status ${status}`
}

export async function apiRequest<T>(
  path: string,
  options: RequestInit = {},
): Promise<T> {
  const headers = new Headers(options.headers)

  if (
    typeof options.body === 'string' &&
    !headers.has('Content-Type')
  ) {
    headers.set('Content-Type', 'application/json')
  }

  const token = sessionStorage.getItem('courier_access_token')

  if (token) {
    headers.set('Authorization', `Bearer ${token}`)
  }

  let response: Response

  try {
    response = await fetch(`${API_BASE_URL}${path}`, {
      ...options,
      headers,
    })
  } catch {
    throw new ApiError(
      'Unable to connect to the backend. Check whether the API server is running.',
      0,
    )
  }

  const contentType = response.headers.get('content-type') ?? ''
  const result = contentType.includes('application/json')
    ? await response.json()
    : await response.text()

  if (!response.ok) {
    throw new ApiError(
      getErrorMessage(result, response.status),
      response.status,
      result,
    )
  }

  return result as T
}

export { API_BASE_URL }
