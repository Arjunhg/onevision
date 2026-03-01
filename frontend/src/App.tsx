/**
 * Root application component.
 *
 * State machine:
 *   lobby ──(join)──► joining ──(call ready)──► incall
 *                                               │
 *                                     (leave / error)
 *                                               ▼
 *                                            lobby
 */
import { useCallback, useEffect, useRef, useState } from 'react'
import { Call, StreamCall, StreamVideo, StreamVideoClient } from '@stream-io/video-react-sdk'
import '@stream-io/video-react-sdk/dist/css/styles.css'

import { createClient, DEFAULT_CALL_ID, DEFAULT_CALL_TYPE } from './stream'
import LobbyScreen, { type LobbyValues } from './components/LobbyScreen'
import CallScreen from './components/CallScreen'
import './App.css'

type AppState = 'lobby' | 'joining' | 'incall'

/** Tell the token server to spawn main.py for the given call. */
async function startAgent(callId: string, callType: string): Promise<void> {
  try {
    await fetch('/api/start-agent', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ call_id: callId, call_type: callType }),
    })
  } catch (err) {
    console.warn('Failed to start agent:', err)
  }
}

/** Tell the token server to stop the running agent process. */
async function stopAgent(): Promise<void> {
  try {
    await fetch('/api/stop-agent', { method: 'POST' })
  } catch { /* ignore */ }
}

export default function App() {
  const [appState, setAppState] = useState<AppState>('lobby')
  const [error, setError]       = useState<string | null>(null)

  // Refs so we can clean up on leave/error without stale-closure issues
  const clientRef = useRef<StreamVideoClient | null>(null)
  const callRef   = useRef<Call | null>(null)

  // Clean up client + call
  const teardown = useCallback(async () => {
    // Stop the Python agent first so it gracefully leaves before we do
    await stopAgent()
    try {
      await callRef.current?.leave()
    } catch { /* ignore */ }
    try {
      await clientRef.current?.disconnectUser()
    } catch { /* ignore */ }
    callRef.current  = null
    clientRef.current = null
  }, [])

  // Clean up if the component unmounts while in a call
  useEffect(() => () => { void teardown() }, [teardown])

  const handleJoin = useCallback(async (values: LobbyValues) => {
    setError(null)
    setAppState('joining')

    try {
      // 1. Create authenticated Stream client
      const { client } = await createClient(
        values.userId,
        values.displayName,
      )
      clientRef.current = client

      // 2. Get-or-create the call
      const callId   = values.callId.trim() || DEFAULT_CALL_ID
      const callType = DEFAULT_CALL_TYPE
      const call     = client.call(callType, callId)
      await call.getOrCreate()
      callRef.current = call

      // 3. Join the call
      await call.join({ create: true })

      // 4. Always start with camera + mic.
      //    The user switches to screen share mid-call via the Controls bar.
      await call.camera.enable()
      await call.microphone.enable()

      // 5. Spawn the Python agent into the SAME call.
      //    token_server.py runs main.py run --call-id <id> as a subprocess.
      await startAgent(callId, callType)

      setAppState('incall')
    } catch (err) {
      console.error('Failed to join call:', err)
      setError(err instanceof Error ? err.message : String(err))
      await teardown()
      setAppState('lobby')
    }
  }, [teardown])

  const handleLeave = useCallback(async () => {
    await teardown()
    setAppState('lobby')
  }, [teardown])

  // ── Render ─────────────────────────────────────────────────────────────────

  if (appState === 'lobby' || appState === 'joining') {
    return (
      <div className="app-root">
        <LobbyScreen
          loading={appState === 'joining'}
          error={error}
          onJoin={handleJoin}
        />
      </div>
    )
  }

  // appState === 'incall' — client and call are guaranteed non-null here
  return (
    <div className="app-root">
      <StreamVideo client={clientRef.current!}>
        <StreamCall call={callRef.current!}>
          <CallScreen onLeave={handleLeave} />
        </StreamCall>
      </StreamVideo>
    </div>
  )
}
