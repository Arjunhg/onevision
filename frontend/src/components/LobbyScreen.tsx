/**
 * LobbyScreen — shown before the user enters a session.
 *
 * Collects:
 *   - Display name (used as Stream user ID + display name)
 *   - Session ID (optional, defaults to "vision-session-1")
 *
 * Mode selection is intentionally absent here. The agent auto-detects
 * which track is active (camera vs screen share). The user switches
 * modes mid-call using the controls bar — one button, zero config.
 */
import { type FormEvent, useState } from 'react'
import { DEFAULT_CALL_ID } from '../stream'
import './LobbyScreen.css'

export interface LobbyValues {
  displayName: string
  userId: string
  callId: string
}

interface Props {
  loading: boolean
  error: string | null
  onJoin: (values: LobbyValues) => void
}

export default function LobbyScreen({ loading, error, onJoin }: Props) {
  const [name, setName]     = useState('')
  const [callId, setCallId] = useState(DEFAULT_CALL_ID)

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault()
    if (!name.trim()) return
    // Sanitise name into a URL-safe user ID
    const userId = name.trim().toLowerCase().replace(/\s+/g, '-')
    onJoin({ displayName: name.trim(), userId, callId })
  }

  return (
    <div className="lobby-root">
      {/* ── Brand header ─────────────────────────────────────────────────── */}
      <header className="lobby-header">
        <div className="lobby-logo">
          <span className="lobby-logo-icon">👁</span>
          <span className="lobby-logo-text">OneVision</span>
        </div>
        <p className="lobby-tagline">Real-time AI learning assistant — watching, listening, guiding</p>
      </header>

      {/* ── Join card ─────────────────────────────────────────────────────── */}
      <div className="lobby-card">
        <h2 className="lobby-card-title">Start a Session</h2>

        <form className="lobby-form" onSubmit={handleSubmit}>

          {/* Name */}
          <label className="form-label">
            Your name
            <input
              className="form-input"
              type="text"
              placeholder="e.g. Alice"
              value={name}
              onChange={(e) => setName(e.target.value)}
              required
              disabled={loading}
              autoComplete="off"
            />
          </label>

          {/* Session ID */}
          <label className="form-label">
            Session ID
            <input
              className="form-input"
              type="text"
              placeholder={DEFAULT_CALL_ID}
              value={callId}
              onChange={(e) => setCallId(e.target.value)}
              disabled={loading}
              autoComplete="off"
            />
            <span className="form-hint">Must match the call ID the agent is listening on.</span>
          </label>

          {/* Mode hint */}
          <div className="mode-hint">
            <span className="mode-hint-icon">💡</span>
            <span>
              Start with your <strong>camera</strong> — use the <strong>Share Screen</strong> button
              during the session to switch the agent to screen analysis mode.
            </span>
          </div>

          {/* Error */}
          {error && <p className="form-error">⚠ {error}</p>}

          {/* Submit */}
          <button
            type="submit"
            className="btn-primary"
            disabled={loading || !name.trim()}
          >
            {loading ? (
              <><span className="spinner" /> Joining…</>
            ) : (
              '📷 Join Session'
            )}
          </button>
        </form>
      </div>

      {/* ── Footer hint ───────────────────────────────────────────────────── */}
      <p className="lobby-footer">
        Make sure <code>main.py serve</code> and <code>token_server.py</code> are running.
      </p>
    </div>
  )
}
