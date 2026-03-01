/**
 * CallScreen — active call UI.
 *
 * Layout:
 *   ┌─ TopBar ──────────────────────────────────────────┐
 *   │  OneVision   [mode badge]   [session ID]  [timer] │
 *   ├───────────────────────────────────────────────────┤
 *   │                                                   │
 *   │         Participant video tiles                   │
 *   │   (student cam / screen share + agent status)     │
 *   │                                                   │
 *   ├─ Controls ────────────────────────────────────────┤
 *   │  [cam] [mic] [screen] ──────────────── [leave]   │
 *   └───────────────────────────────────────────────────┘
 */
import { useEffect, useState } from 'react'
import {
  ParticipantView,
  useCall,
  useCallStateHooks,
} from '@stream-io/video-react-sdk'
import Controls from './Controls'
import './CallScreen.css'

interface Props {
  onLeave: () => Promise<void>
}

export default function CallScreen({ onLeave }: Props) {
  const call = useCall()
  const { useParticipants, useLocalParticipant, useScreenShareState } = useCallStateHooks()
  const participants     = useParticipants()
  const localParticipant = useLocalParticipant()
  const { status: ssStatus } = useScreenShareState()
  const isSharing = ssStatus === 'enabled'

  // Elapsed session timer
  const [elapsed, setElapsed] = useState(0)
  useEffect(() => {
    const timer = setInterval(() => setElapsed((s) => s + 1), 1000)
    return () => clearInterval(timer)
  }, [])

  // Remote participants (agent + any other users)
  const remoteParticipants = participants.filter(
    (p) => p.sessionId !== localParticipant?.sessionId,
  )

  const callId = call?.id ?? 'unknown'

  const formatTime = (secs: number) => {
    const m = String(Math.floor(secs / 60)).padStart(2, '0')
    const s = String(secs % 60).padStart(2, '0')
    return `${m}:${s}`
  }

  return (
    <div className="call-root">

      {/* ── Top bar ──────────────────────────────────────────────────────── */}
      <header className="call-topbar">
        <div className="topbar-brand">
          <span className="topbar-logo">👁</span>
          <span className="topbar-title">OneVision</span>
        </div>

        <div className="topbar-center">
          <span className="topbar-session">#{callId}</span>
        </div>

        <div className="topbar-right">
          <ActiveModeBadge isSharing={isSharing} />
          <span className="topbar-timer">{formatTime(elapsed)}</span>
          <AgentStatusBadge hasAgent={remoteParticipants.length > 0} />
        </div>
      </header>

      {/* ── Main stage ───────────────────────────────────────────────────── */}
      <main className="call-stage">
        {/* Local participant — the student */}
        {localParticipant && (
          <div className="tile tile--local">
            <ParticipantView
              participant={localParticipant}
              className="participant-view"
            />
            <div className="tile-label">You</div>
          </div>
        )}

        {/* Remote participants — agent voice + any screen shares */}
        {remoteParticipants.map((p) => (
          <div key={p.sessionId} className="tile tile--remote">
            <ParticipantView
              participant={p}
              className="participant-view"
            />
            <div className="tile-label">{p.name ?? p.userId ?? 'Agent'}</div>
          </div>
        ))}

        {/* Placeholder when agent hasn't joined yet */}
        {remoteParticipants.length === 0 && (
          <div className="tile tile--placeholder">
            <div className="agent-placeholder">
              <span className="agent-placeholder-icon">🤖</span>
              <p className="agent-placeholder-text">Waiting for AI agent to join…</p>
              <p className="agent-placeholder-hint">
                Make sure <code>main.py serve</code> is running and the webhook is registered.
              </p>
            </div>
          </div>
        )}
      </main>

      {/* ── Controls ─────────────────────────────────────────────────────── */}
      <Controls onLeave={onLeave} />
    </div>
  )
}

// ── Active mode badge — shows what track is currently being analysed ────────

function ActiveModeBadge({ isSharing }: { isSharing: boolean }) {
  return (
    <span className={`mode-badge ${isSharing ? 'mode-badge--screen' : 'mode-badge--camera'}`}>
      {isSharing ? '🖥️ Screen share' : '📷 Camera'}
    </span>
  )
}

// ── Agent status badge ──────────────────────────────────────────────────────

function AgentStatusBadge({ hasAgent }: { hasAgent: boolean }) {
  return (
    <span className={`agent-badge ${hasAgent ? 'agent-badge--connected' : 'agent-badge--waiting'}`}>
      <span className="agent-badge-dot" />
      {hasAgent ? 'Agent connected' : 'Waiting for agent'}
    </span>
  )
}
