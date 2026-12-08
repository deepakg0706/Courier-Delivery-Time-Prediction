import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useState,
  type ReactNode,
} from 'react'
import { apiRequest } from '../lib/api'

export interface AuthUser {
  user_id: number
  full_name: string
  email: string
  role: 'customer' | 'admin'
  is_active: boolean
  created_at: string
}

interface TokenResponse {
  access_token: string
  token_type: string
}

interface RegisterPayload {
  full_name: string
  email: string
  password: string
}

interface AuthContextValue {
  user: AuthUser | null
  isLoading: boolean
  login: (email: string, password: string) => Promise<void>
  register: (payload: RegisterPayload) => Promise<void>
  logout: () => void
}

const AuthContext = createContext<AuthContextValue | undefined>(undefined)

export function AuthProvider({ children }: { children: ReactNode }) {
  const [user, setUser] = useState<AuthUser | null>(null)
  const [isLoading, setIsLoading] = useState(true)

  const loadCurrentUser = useCallback(async () => {
    const token = sessionStorage.getItem('courier_access_token')

    if (!token) {
      setUser(null)
      setIsLoading(false)
      return
    }

    try {
      const currentUser = await apiRequest<AuthUser>('/auth/me')
      setUser(currentUser)
    } catch {
      sessionStorage.removeItem('courier_access_token')
      setUser(null)
    } finally {
      setIsLoading(false)
    }
  }, [])

  useEffect(() => {
    void loadCurrentUser()
  }, [loadCurrentUser])

  const login = useCallback(async (email: string, password: string) => {
    const formData = new URLSearchParams()
    formData.set('username', email)
    formData.set('password', password)

    const tokenResponse = await apiRequest<TokenResponse>('/auth/login', {
      method: 'POST',
      body: formData,
    })

    sessionStorage.setItem(
      'courier_access_token',
      tokenResponse.access_token,
    )

    try {
      const currentUser = await apiRequest<AuthUser>('/auth/me')
      setUser(currentUser)
    } catch (error) {
      sessionStorage.removeItem('courier_access_token')
      setUser(null)
      throw error
    }
  }, [])

  const register = useCallback(async (payload: RegisterPayload) => {
    await apiRequest<AuthUser>('/auth/register', {
      method: 'POST',
      body: JSON.stringify(payload),
    })

    // Sign in automatically after successful registration.
    await login(payload.email, payload.password)
  }, [login])

  const logout = useCallback(() => {
    sessionStorage.removeItem('courier_access_token')
    setUser(null)
  }, [])

  return (
    <AuthContext.Provider
      value={{ user, isLoading, login, register, logout }}
    >
      {children}
    </AuthContext.Provider>
  )
}

export function useAuth() {
  const context = useContext(AuthContext)

  if (!context) {
    throw new Error('useAuth must be used inside AuthProvider')
  }

  return context
}
