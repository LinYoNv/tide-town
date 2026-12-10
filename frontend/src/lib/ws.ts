import { getApiBase, getStoredToken, setStoredToken } from './api';

export interface WsMessage {
  type: string;
  payload?: Record<string, unknown>;
  [key: string]: unknown;
}

export type WsConnectionStatus = 'disconnected' | 'connecting' | 'reconnecting' | 'connected';

type WsListener = (msg: WsMessage) => void;
type WsStatusListener = (status: WsConnectionStatus) => void;
type WsReconnectListener = () => void;
type WsAuthErrorListener = (detail: { code: number; reason: string }) => void;

const HEARTBEAT_MS = 30_000;
const PONG_TIMEOUT_MS = 12_000;
const WAKE_PING_THROTTLE_MS = 5_000;
const BASE_RETRY_MS = 1_500;
const MAX_RETRY_MS = 30_000;
const WS_CLOSE_AUTH_FAILED = 4401;

function normalizeWsFrame(raw: Record<string, unknown>): WsMessage | null {
  if (!raw || typeof raw.type !== 'string' || !raw.type) return null;
  const payload =
    raw.payload && typeof raw.payload === 'object' && !Array.isArray(raw.payload)
      ? (raw.payload as Record<string, unknown>)
      : undefined;

  // Flatten payload properties onto top-level while preserving raw top-level overrides
  // so both `{ type, payload: { character_id } }` and `{ type, character_id }` work uniformly.
  if (payload) {
    return {
      ...payload,
      ...raw,
      payload,
      type: raw.type,
    };
  }
  return raw as WsMessage;
}

/**
 * M2/v5 real-time WebSocket client:
 * - Connects to WS /api/ws?client=web (with cookie credentials and optional bearer token)
 * - 30s heartbeat `{"type":"ping"}` with 12s pong/activity timeout to close half-open sockets
 * - Stops reconnect loop on 4401 auth failure and notifies auth error listeners
 * - Exponential backoff auto-reconnect with jitter + visibility/online recovery + onReconnect hooks
 * - Event fan-out to global store and page subscribers
 */
class TownWsClient {
  private ws: WebSocket | null = null;
  private listeners = new Set<WsListener>();
  private statusListeners = new Set<WsStatusListener>();
  private reconnectListeners = new Set<WsReconnectListener>();
  private authErrorListeners = new Set<WsAuthErrorListener>();
  private status: WsConnectionStatus = 'disconnected';
  private shouldConnect = false;
  private hasConnectedOnce = false;
  private retryCount = 0;
  private retryTimer: number | null = null;
  private pingTimer: number | null = null;
  private pongTimer: number | null = null;
  private lastServerActivityAt = 0;
  private lifecycleBound = false;

  private handleOnlineOrVisible = () => {
    if (!this.shouldConnect) return;
    if (typeof document !== 'undefined' && document.visibilityState === 'hidden') return;
    if (!this.ws || this.ws.readyState === WebSocket.CLOSED) {
      this.clearRetryTimer();
      this.retryCount = 0;
      this.openSocket();
      return;
    }
    if (
      this.ws.readyState === WebSocket.OPEN &&
      this.pongTimer === null &&
      Date.now() - this.lastServerActivityAt >= WAKE_PING_THROTTLE_MS
    ) {
      this.sendHeartbeat(this.ws);
    }
  };

  private bindLifecycle(): void {
    if (this.lifecycleBound || typeof window === 'undefined') return;
    this.lifecycleBound = true;
    window.addEventListener('online', this.handleOnlineOrVisible);
    if (typeof document !== 'undefined') {
      document.addEventListener('visibilitychange', this.handleOnlineOrVisible);
    }
  }

  private setStatus(next: WsConnectionStatus): void {
    if (this.status === next) return;
    this.status = next;
    for (const fn of this.statusListeners) {
      try {
        fn(next);
      } catch {
        // isolate listener failure
      }
    }
  }

  getStatus(): WsConnectionStatus {
    return this.status;
  }

  onStatusChange(listener: WsStatusListener): () => void {
    this.statusListeners.add(listener);
    return () => {
      this.statusListeners.delete(listener);
    };
  }

  onReconnect(listener: WsReconnectListener): () => void {
    this.reconnectListeners.add(listener);
    return () => {
      this.reconnectListeners.delete(listener);
    };
  }

  onAuthError(listener: WsAuthErrorListener): () => void {
    this.authErrorListeners.add(listener);
    return () => {
      this.authErrorListeners.delete(listener);
    };
  }

  private buildWsUrl(): string {
    const apiBase = getApiBase();
    const origin = apiBase || (typeof window !== 'undefined' ? window.location.origin : '');
    const wsOrigin = origin.replace(/^http/i, 'ws');
    const token = getStoredToken();
    const qs = new URLSearchParams({ client: 'web' });
    if (token) qs.set('token', token);
    return `${wsOrigin}/api/ws?${qs.toString()}`;
  }

  connect(): void {
    if (typeof window === 'undefined') return;
    this.bindLifecycle();
    this.shouldConnect = true;
    if (
      this.ws &&
      (this.ws.readyState === WebSocket.OPEN || this.ws.readyState === WebSocket.CONNECTING)
    ) {
      return;
    }
    this.clearRetryTimer();
    this.retryCount = 0;
    this.openSocket();
  }

  disconnect(): void {
    this.shouldConnect = false;
    this.hasConnectedOnce = false;
    this.clearTimers();
    if (this.ws) {
      try {
        this.ws.onclose = null;
        this.ws.close(1000, 'client_disconnect');
      } catch {
        // ignore close error
      }
      this.ws = null;
    }
    this.retryCount = 0;
    this.setStatus('disconnected');
  }

  subscribe(listener: WsListener): () => void {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  }

  subscribeTypes(types: string[], listener: WsListener): () => void {
    const set = new Set(types);
    return this.subscribe((msg) => {
      if (set.has(msg.type)) {
        listener(msg);
      }
    });
  }

  send(payload: Record<string, unknown>): boolean {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) return false;
    try {
      this.ws.send(JSON.stringify(payload));
      return true;
    } catch {
      return false;
    }
  }

  private clearRetryTimer(): void {
    if (this.retryTimer !== null && typeof window !== 'undefined') {
      window.clearTimeout(this.retryTimer);
      this.retryTimer = null;
    }
  }

  private clearPingTimer(): void {
    if (this.pingTimer !== null && typeof window !== 'undefined') {
      window.clearInterval(this.pingTimer);
      this.pingTimer = null;
    }
  }

  private clearPongTimer(): void {
    if (this.pongTimer !== null && typeof window !== 'undefined') {
      window.clearTimeout(this.pongTimer);
      this.pongTimer = null;
    }
  }

  private clearTimers(): void {
    this.clearRetryTimer();
    this.clearPingTimer();
    this.clearPongTimer();
  }

  private sendHeartbeat(socket: WebSocket): void {
    if (typeof window === 'undefined') return;
    if (this.ws !== socket || socket.readyState !== WebSocket.OPEN) return;
    if (this.pongTimer !== null) return;
    try {
      socket.send(JSON.stringify({ type: 'ping' }));
    } catch {
      try {
        socket.close(4000, 'heartbeat_send_failed');
      } catch {
        // ignore
      }
      return;
    }
    this.pongTimer = window.setTimeout(() => {
      this.pongTimer = null;
      if (this.ws !== socket) return;
      this.clearPingTimer();
      try {
        socket.close(4000, 'heartbeat_timeout');
      } catch {
        // ignore close error
      }
    }, PONG_TIMEOUT_MS);
  }

  private scheduleReconnect(): void {
    if (!this.shouldConnect || typeof window === 'undefined') return;
    this.clearRetryTimer();
    const attempt = Math.min(this.retryCount, 6);
    this.retryCount += 1;
    const baseDelay = Math.min(MAX_RETRY_MS, BASE_RETRY_MS * Math.pow(2, attempt));
    const jitter = Math.round(baseDelay * (0.15 * Math.random()));
    this.retryTimer = window.setTimeout(() => {
      this.retryTimer = null;
      this.openSocket();
    }, baseDelay + jitter);
  }

  private openSocket(): void {
    if (!this.shouldConnect || typeof window === 'undefined') return;
    this.setStatus(this.hasConnectedOnce || this.retryCount > 0 ? 'reconnecting' : 'connecting');
    try {
      const socket = new WebSocket(this.buildWsUrl());
      this.ws = socket;

      socket.onopen = () => {
        if (this.ws !== socket) return;
        const isReconnect = this.hasConnectedOnce;
        this.hasConnectedOnce = true;
        this.retryCount = 0;
        this.lastServerActivityAt = Date.now();
        this.clearTimers();
        this.setStatus('connected');
        this.pingTimer = window.setInterval(() => {
          this.sendHeartbeat(socket);
        }, HEARTBEAT_MS);
        if (isReconnect) {
          for (const cb of this.reconnectListeners) {
            try {
              cb();
            } catch {
              // isolate individual reconnect subscriber errors
            }
          }
        }
      };

      socket.onmessage = (event) => {
        if (this.ws !== socket) return;
        this.lastServerActivityAt = Date.now();
        this.clearPongTimer();
        try {
          const parsed = JSON.parse(String(event.data)) as Record<string, unknown>;
          const normalized = normalizeWsFrame(parsed);
          if (!normalized) return;
          for (const listener of this.listeners) {
            try {
              listener(normalized);
            } catch {
              // isolate individual subscriber errors
            }
          }
        } catch {
          // ignore non-JSON frame
        }
      };

      socket.onclose = (event) => {
        if (this.ws !== socket) return;
        this.ws = null;
        this.clearPingTimer();
        this.clearPongTimer();

        if (event.code === WS_CLOSE_AUTH_FAILED) {
          this.shouldConnect = false;
          this.hasConnectedOnce = false;
          this.retryCount = 0;
          this.clearRetryTimer();
          setStoredToken(null);
          this.setStatus('disconnected');
          const detail = {
            code: event.code,
            reason: event.reason || 'Unauthorized',
          };
          for (const fn of this.authErrorListeners) {
            try {
              fn(detail);
            } catch {
              // isolate listener failure
            }
          }
          return;
        }

        if (!this.shouldConnect) {
          this.setStatus('disconnected');
          return;
        }
        this.setStatus('reconnecting');
        this.scheduleReconnect();
      };

      socket.onerror = () => {
        // Close event follows and triggers clean exponential backoff
      };
    } catch {
      this.setStatus(this.shouldConnect ? 'reconnecting' : 'disconnected');
      this.scheduleReconnect();
    }
  }
}

export const townWs = new TownWsClient();
