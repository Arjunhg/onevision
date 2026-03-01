/**
 * Stream Video client factory and token helpers.
 *
 * The token server (token_server.py) runs on http://127.0.0.1:8001.
 * In the Vite dev server the /api/* proxy rewrites to that port so no
 * CORS issues occur in development.
 */
import { StreamVideoClient, type User } from '@stream-io/video-react-sdk'

/** Default call configuration — matches what the Python agent joins. */
export const DEFAULT_CALL_TYPE = 'default'
export const DEFAULT_CALL_ID  = 'vision-session-1'

/** Vite env: VITE_TOKEN_API_URL overrides the proxy path. */
const TOKEN_API = import.meta.env.VITE_TOKEN_API_URL ?? '/api'

// ─── Token fetching ──────────────────────────────────────────────────────────

export interface TokenResponse {
  token: string
  api_key: string
}

/**
 * Fetch a Stream Video JWT for the given user from the token server.
 * Throws on network error or non-200 response.
 */
export async function fetchToken(userId: string): Promise<TokenResponse> {
  const url = `${TOKEN_API}/token?user_id=${encodeURIComponent(userId)}`
  const res = await fetch(url)
  if (!res.ok) {
    const body = await res.text()
    throw new Error(`Token server error ${res.status}: ${body}`)
  }
  return (await res.json()) as TokenResponse
}

// ─── Client factory ──────────────────────────────────────────────────────────

export interface ClientBundle {
  client: StreamVideoClient
  apiKey: string
}

/**
 * Create and connect a StreamVideoClient for the given user.
 * The returned client must be disconnected on cleanup.
 */
export async function createClient(userId: string, userName: string): Promise<ClientBundle> {
  const { token, api_key: apiKey } = await fetchToken(userId)

  const user: User = {
    id: userId,
    name: userName,
    type: 'authenticated',
  }

  const client = new StreamVideoClient({
    apiKey,
    user,
    token,
  })

  return { client, apiKey }
}
