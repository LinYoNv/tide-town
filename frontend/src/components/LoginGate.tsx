import { useRef, useState, type FormEvent } from 'react';
import {
  Home,
  Lock,
  Server,
  AlertCircle,
  Loader2,
  ChevronDown,
  ChevronUp,
  WifiOff,
  RefreshCw,
  Check,
} from 'lucide-react';
import {
  ApiError,
  api,
  getApiBase,
  isCapacitorNative,
  setApiBase,
} from '../lib/api';
import { syncNativePushCredentials } from '../lib/nativePush';
import { SERVER_PRESETS, normalizeHttpUrl } from '../lib/serverPresets';
import { useAppStore } from '../stores/appStore';

const FOCUS_RING =
  'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D]';

const INPUT_FOCUS_RING =
  'focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]';

export function LoginGate() {
  const authStatus = useAppStore((s) => s.authStatus);
  const bootstrapError = useAppStore((s) => s.bootstrapError);
  const checkAuth = useAppStore((s) => s.checkAuth);
  const setAuthenticated = useAppStore((s) => s.setAuthenticated);

  const nativeApp = isCapacitorNative();

  const [password, setPassword] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [retrying, setRetrying] = useState(false);
  const [error, setError] = useState<{ code: string; message: string } | null>(null);
  const [showAdvanced, setShowAdvanced] = useState(() => isCapacitorNative());
  const [apiBaseInput, setApiBaseInput] = useState(() => getApiBase());
  const apiBaseInputRef = useRef<HTMLInputElement>(null);

  const normalizedApiBase = apiBaseInput.trim().replace(/\/+$/, '');
  const isApiBaseError =
    error?.code === 'MISSING_API_BASE' || error?.code === 'INVALID_API_BASE';

  const validateApiBaseInput = (): { ok: true; value: string } | { ok: false } => {
    const trimmed = apiBaseInput.trim();
    if (!trimmed) {
      if (nativeApp) {
        setShowAdvanced(true);
        setError({ code: 'MISSING_API_BASE', message: '请先填写你的服务端地址' });
        requestAnimationFrame(() => apiBaseInputRef.current?.focus());
        return { ok: false };
      }
      return { ok: true, value: '' };
    }
    const normalized = normalizeHttpUrl(trimmed);
    if (!normalized) {
      setShowAdvanced(true);
      setError({
        code: 'INVALID_API_BASE',
        message: '服务端地址必须以 http:// 或 https:// 开头',
      });
      requestAnimationFrame(() => apiBaseInputRef.current?.focus());
      return { ok: false };
    }
    return { ok: true, value: normalized };
  };

  const handleSelectPreset = (presetUrl: string) => {
    setApiBaseInput(presetUrl);
    setApiBase(presetUrl);
    setError(null);
  };

  const handleRetryConnect = async () => {
    const apiBaseCheck = validateApiBaseInput();
    if (!apiBaseCheck.ok) return;
    setRetrying(true);
    setError(null);
    setApiBase(apiBaseCheck.value);
    if (apiBaseCheck.value !== apiBaseInput) {
      setApiBaseInput(apiBaseCheck.value);
    }
    try {
      await checkAuth();
    } finally {
      setRetrying(false);
    }
  };

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    const apiBaseCheck = validateApiBaseInput();
    if (!apiBaseCheck.ok) return;
    if (!password) {
      setError({ code: 'EMPTY_PASSWORD', message: '请输入访问密码' });
      return;
    }
    setSubmitting(true);
    setError(null);
    setApiBase(apiBaseCheck.value);
    if (apiBaseCheck.value !== apiBaseInput) {
      setApiBaseInput(apiBaseCheck.value);
    }
    try {
      const activeBase = getApiBase();
      const loginRes = await api.login({
        password,
        device_name: nativeApp ? 'Android APK' : 'Web Browser',
        device_type: nativeApp ? 'android_apk' : 'web',
        issue_token: nativeApp || Boolean(activeBase),
      });
      if (nativeApp && loginRes.token?.trim()) {
        void syncNativePushCredentials({
          serverUrl: activeBase,
          token: loginRes.token.trim(),
          onlyIfRunningOrError: true,
        });
      }
      setPassword('');
      await setAuthenticated();
    } catch (err) {
      if (err instanceof ApiError) {
        setError({ code: err.code, message: err.message });
      } else {
        setError({
          code: 'LOGIN_ERROR',
          message: err instanceof Error ? err.message : '登录失败，请稍后重试',
        });
      }
    } finally {
      setSubmitting(false);
    }
  };

  const renderServerSettings = () => (
    <div className="pt-2 border-t border-[#F0EAE0]">
      <button
        type="button"
        data-testid="login-server-settings-toggle"
        aria-expanded={showAdvanced}
        aria-controls="login-api-base-panel"
        onClick={() => setShowAdvanced((v) => !v)}
        className={`w-full flex items-center justify-between text-xs text-[#7B6F65] hover:text-[#2C2520] py-1.5 rounded-lg cursor-pointer ${FOCUS_RING}`}
      >
        <span className="inline-flex items-center gap-1.5">
          <Server className="w-3.5 h-3.5" aria-hidden="true" />
          连接设置（切换服务器地址）
        </span>
        {showAdvanced ? (
          <ChevronUp className="w-3.5 h-3.5" aria-hidden="true" />
        ) : (
          <ChevronDown className="w-3.5 h-3.5" aria-hidden="true" />
        )}
      </button>

      {showAdvanced && (
        <div id="login-api-base-panel" className="mt-2.5 space-y-2">
          <div className="space-y-0.5">
            <label
              htmlFor="login-api-base-input"
              className="block text-[11px] font-medium text-[#6E6259]"
            >
              API Base URL
            </label>
            <p id="login-api-base-hint" className="text-[11px] text-[#8C7F74] leading-snug">
              {nativeApp
                ? SERVER_PRESETS.length > 0
                  ? '请填写你的潮汐小镇服务端地址，或点下方预设一键填入'
                  : '请填写你的潮汐小镇服务端地址（例如 https://town.example.com）'
                : SERVER_PRESETS.length > 0
                  ? '留空使用当前同源站点，或点下方预设切换远端地址'
                  : '留空使用当前同源站点，或填写自定义远端地址（例如 https://town.example.com）'}
            </p>
          </div>
          <input
            ref={apiBaseInputRef}
            id="login-api-base-input"
            name="api_base"
            data-testid="login-api-base-input"
            type="url"
            inputMode="url"
            autoComplete="url"
            autoCorrect="off"
            autoCapitalize="none"
            spellCheck={false}
            aria-invalid={isApiBaseError ? true : undefined}
            aria-describedby={
              isApiBaseError
                ? 'login-api-base-hint login-form-error'
                : 'login-api-base-hint'
            }
            value={apiBaseInput}
            onChange={(e) => {
              setApiBaseInput(e.target.value);
              if (isApiBaseError) setError(null);
            }}
            placeholder="例如 https://town.example.com"
            className={`w-full min-w-0 px-3 py-2 rounded-lg bg-[#FAF7F2] border border-[#E8E0D5] text-xs font-mono text-[#2C2520] placeholder:text-[#9C8F84] focus:border-[#C86D4E] focus:bg-white motion-safe:transition-colors ${INPUT_FOCUS_RING}`}
          />
          {SERVER_PRESETS.length > 0 && (
            <div
              role="group"
              aria-label="快捷切换服务器地址"
              data-testid="login-server-presets"
              className="flex flex-wrap gap-1.5"
            >
              {SERVER_PRESETS.map((preset) => {
                const isActive = normalizedApiBase === preset.url;
                return (
                  <button
                    key={preset.id}
                    type="button"
                    data-testid={`login-preset-${preset.id}`}
                    aria-pressed={isActive}
                    title={preset.desc}
                    onClick={() => handleSelectPreset(preset.url)}
                    className={`inline-flex items-center gap-1 min-h-[30px] max-w-full px-2.5 py-1 rounded-lg border text-[11px] leading-tight whitespace-nowrap motion-safe:transition-colors cursor-pointer ${FOCUS_RING} ${
                      isActive
                        ? 'bg-[#FCEEE8] border-[#C86D4E] text-[#9E4528] font-medium shadow-2xs'
                        : 'bg-[#FAF7F2] border-[#E5DACB] text-[#5F544B] hover:border-[#C86D4E]/60 hover:bg-[#F5EFE6] hover:text-[#2C2520]'
                    }`}
                  >
                    {isActive && <Check className="w-3 h-3 shrink-0" aria-hidden="true" />}
                    <span className="truncate">{preset.label}</span>
                  </button>
                );
              })}
            </div>
          )}
        </div>
      )}
    </div>
  );

  const renderErrorAlert = () =>
    error ? (
      <div
        id="login-form-error"
        data-testid="login-error"
        role="alert"
        className="flex items-start gap-2.5 p-3.5 rounded-xl bg-[#FDF0EF] border border-[#F3C4C1] text-[#A63530] text-xs leading-relaxed"
      >
        <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" aria-hidden="true" />
        <div className="min-w-0 break-words">
          <span className="font-mono font-semibold mr-1.5">[{error.code}]</span>
          <span>{error.message}</span>
        </div>
      </div>
    ) : null;

  return (
    <main
      data-testid="login-gate"
      className="min-h-[100dvh] w-full bg-[#FAF7F2] text-[#2C2520] flex flex-col items-center justify-center px-4 py-8"
      style={{
        paddingTop: 'max(2rem, var(--sat))',
        paddingBottom: 'max(2rem, var(--sab))',
      }}
    >
      <div className="w-full max-w-md bg-white border border-[#E8E0D5] rounded-3xl shadow-[0_8px_32px_rgba(44,37,32,0.06)] p-7 sm:p-9">
        <div className="flex flex-col items-center text-center mb-7">
          <div
            aria-hidden="true"
            className="w-14 h-14 rounded-2xl bg-[#FCEEE8] border border-[#F3D8CC] flex items-center justify-center mb-4 text-[#C86D4E]"
          >
            <Home className="w-7 h-7" strokeWidth={1.8} />
          </div>
          <h1 className="text-xl font-semibold tracking-tight text-[#2C2520]">
            潮汐小镇
          </h1>
          <p className="text-sm text-[#6E6259] mt-1.5">
            {bootstrapError
              ? 'Tide Town · 服务暂时不可达'
              : 'Tide Town · 请验证身份后进入'}
          </p>
        </div>

        {authStatus === 'checking' ? (
          <div
            data-testid="login-checking"
            className="flex flex-col items-center justify-center py-8 text-[#6E6259] gap-3"
          >
            <Loader2
              className="w-6 h-6 motion-safe:animate-spin text-[#C86D4E]"
              aria-hidden="true"
            />
            <span className="text-sm">正在确认登录状态…</span>
          </div>
        ) : bootstrapError ? (
          <div data-testid="login-offline-card" className="space-y-4">
            <div
              role="alert"
              className="p-4 rounded-2xl bg-[#FDF5E8] border border-[#F0D9B5] text-[#7D4F1D] space-y-2"
            >
              <div className="flex items-center gap-2 font-semibold text-sm">
                <WifiOff className="w-4 h-4 shrink-0 text-[#B87328]" aria-hidden="true" />
                <span>暂时无法连接到小镇服务端</span>
              </div>
              <p className="text-xs leading-relaxed text-[#7D4F1D]/90 break-words">
                {bootstrapError}
              </p>
              <p className="text-[11px] text-[#9A6B36]">
                请确认网络已连通或服务已启动；若服务器地址已变更，可在下方切换后重试。
              </p>
            </div>

            {renderErrorAlert()}

            <button
              type="button"
              data-testid="login-retry-btn"
              disabled={retrying}
              onClick={() => void handleRetryConnect()}
              className={`w-full py-3 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] motion-safe:active:scale-[0.99] disabled:opacity-60 text-white text-sm font-medium motion-safe:transition-all flex items-center justify-center gap-2 cursor-pointer ${FOCUS_RING}`}
            >
              {retrying ? (
                <>
                  <Loader2 className="w-4 h-4 motion-safe:animate-spin" aria-hidden="true" />
                  <span>正在重新连接…</span>
                </>
              ) : (
                <>
                  <RefreshCw className="w-4 h-4" aria-hidden="true" />
                  <span>重试连接</span>
                </>
              )}
            </button>

            {renderServerSettings()}
          </div>
        ) : (
          <form noValidate onSubmit={handleSubmit} className="space-y-4">
            <div>
              <label
                htmlFor="login-password-input"
                className="block text-xs font-medium text-[#6E6259] mb-1.5"
              >
                访问密码
              </label>
              <div className="relative">
                <Lock
                  className="w-4 h-4 text-[#9C8F84] absolute left-3.5 top-1/2 -translate-y-1/2 pointer-events-none"
                  aria-hidden="true"
                />
                <input
                  id="login-password-input"
                  name="password"
                  data-testid="login-password"
                  type="password"
                  autoComplete="current-password"
                  enterKeyHint="go"
                  autoFocus
                  aria-invalid={
                    error &&
                    (error.code === 'EMPTY_PASSWORD' ||
                      error.code === 'ERR_INVALID_PASSWORD' ||
                      error.code === 'HTTP_401')
                      ? true
                      : undefined
                  }
                  aria-describedby={error ? 'login-form-error' : undefined}
                  value={password}
                  onChange={(e) => {
                    setPassword(e.target.value);
                    if (error?.code === 'EMPTY_PASSWORD') setError(null);
                  }}
                  placeholder="请输入小镇访问密码"
                  className={`w-full pl-10 pr-4 py-3 rounded-xl bg-[#FAF7F2] border border-[#E8E0D5] text-sm text-[#2C2520] placeholder:text-[#9C8F84] focus:border-[#C86D4E] focus:bg-white motion-safe:transition-colors ${INPUT_FOCUS_RING}`}
                />
              </div>
            </div>

            {renderErrorAlert()}

            <button
              type="submit"
              data-testid="login-submit"
              disabled={submitting}
              className={`w-full py-3 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] motion-safe:active:scale-[0.99] disabled:opacity-60 text-white text-sm font-medium motion-safe:transition-all flex items-center justify-center gap-2 cursor-pointer ${FOCUS_RING}`}
            >
              {submitting ? (
                <>
                  <Loader2 className="w-4 h-4 motion-safe:animate-spin" aria-hidden="true" />
                  <span>正在验证…</span>
                </>
              ) : (
                <span>进入小镇</span>
              )}
            </button>

            {renderServerSettings()}
          </form>
        )}
      </div>

      <footer className="mt-6 max-w-md px-2 text-center space-y-1.5 text-[11px] leading-relaxed text-[#9C8F84]">
        <p>Tide Town · 本地私密陪伴空间</p>
        <p data-testid="login-free-notice">
          本项目免费公开（禁止商业售卖），唯一官方仓库{' '}
          <a
            href="https://github.com/LinYoNv/tide-town"
            target="_blank"
            rel="noopener noreferrer"
            className={`underline decoration-[#D6C9BC] underline-offset-2 hover:text-[#6E6259] motion-safe:transition-colors rounded ${FOCUS_RING}`}
          >
            github.com/LinYoNv/tide-town
          </a>
          ；如为付费购得，请立即申请退款。
        </p>
      </footer>
    </main>
  );
}
