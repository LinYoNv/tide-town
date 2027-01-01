import { useCallback, useEffect, useId, useRef, useState, type FormEvent, type KeyboardEvent } from 'react';
import {
  Cloud,
  CloudFog,
  CloudLightning,
  CloudRain,
  CloudSnow,
  CloudSun,
  Loader2,
  MapPin,
  RefreshCw,
  Search,
  Sun,
  Thermometer,
} from 'lucide-react';
import { api, type LocalWeatherResponse, type WeatherEffectiveView } from '../../lib/api';
import type { WeatherLocation } from '../../lib/types';
import { useAppStore } from '../../stores/appStore';

const FOCUS_RING =
  'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D]';
const INPUT_CLS =
  'w-full min-h-[44px] px-3 py-2 rounded-xl bg-[#FAF7F2] border border-[#E8E0D5] text-sm text-[#2C2520] placeholder:text-[#9C8F84] focus:border-[#C86D4E] focus:bg-white focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]';

/** Preset weather types offered by the 2A temporary override panel (WMO codes). */
export const WEATHER_OVERRIDE_PRESETS: ReadonlyArray<{
  key: string;
  label: string;
  condition: string;
  weather_code: number;
}> = [
  { key: 'clear', label: '晴', condition: 'clear', weather_code: 0 },
  { key: 'partly_cloudy', label: '多云', condition: 'partly_cloudy', weather_code: 2 },
  { key: 'overcast', label: '阴', condition: 'overcast', weather_code: 3 },
  { key: 'fog', label: '雾', condition: 'fog', weather_code: 45 },
  { key: 'rain', label: '雨', condition: 'rain', weather_code: 63 },
  { key: 'snow', label: '雪', condition: 'snow', weather_code: 73 },
  { key: 'thunderstorm', label: '雷雨', condition: 'thunderstorm', weather_code: 95 },
];

export const WEATHER_OVERRIDE_DURATIONS: ReadonlyArray<{ value: string; label: string }> = [
  { value: '1h', label: '1 小时' },
  { value: '3h', label: '3 小时' },
  { value: 'end_of_day', label: '至今日结束' },
];

export const WEATHER_TEMP_MIN = -30;
export const WEATHER_TEMP_MAX = 45;

function clampTemp(value: number): number {
  if (!Number.isFinite(value)) return 20;
  return Math.min(WEATHER_TEMP_MAX, Math.max(WEATHER_TEMP_MIN, Math.round(value)));
}

function formatTemp(value: number | null | undefined, digits = 0): string {
  if (typeof value !== 'number' || !Number.isFinite(value)) return '--';
  return `${value.toFixed(digits)}°C`;
}

function formatObservedAt(raw: string | null | undefined): string {
  if (!raw) return '暂无更新时间';
  const parsed = Date.parse(raw);
  if (!Number.isFinite(parsed)) return raw;
  const date = new Date(parsed);
  const pad = (n: number) => String(n).padStart(2, '0');
  return `${pad(date.getMonth() + 1)}-${pad(date.getDate())} ${pad(date.getHours())}:${pad(date.getMinutes())}`;
}

function resolveWeatherIcon(weatherCode: number | null, isDay: boolean) {
  if (weatherCode === null || !Number.isFinite(weatherCode)) return isDay ? Sun : Cloud;
  if ([51, 53, 55, 56, 57, 61, 63, 65, 66, 67, 80, 81, 82].includes(weatherCode)) return CloudRain;
  if ([71, 73, 75, 77, 85, 86].includes(weatherCode)) return CloudSnow;
  if ([45, 48].includes(weatherCode)) return CloudFog;
  if ([95, 96, 99].includes(weatherCode)) return CloudLightning;
  if ([2, 3].includes(weatherCode)) return Cloud;
  return isDay ? Sun : Cloud;
}

type WeatherAction = 'load' | 'toggle' | 'select' | 'refresh' | 'apply' | 'clear';

type EffectiveStatus = 'real' | 'override' | 'cached' | 'idle';

function resolveEffectiveStatus(effective: WeatherEffectiveView | null): EffectiveStatus {
  if (!effective) return 'idle';
  if (effective.mode === 'override') return 'override';
  if (effective.mode === 'virtual') return 'idle';
  if (!effective.is_fresh || effective.last_error) return 'cached';
  return 'real';
}

const STATUS_META: Record<EffectiveStatus, { label: string; tone: string }> = {
  real: { label: '实时', tone: 'bg-[#EEF5F0] border-[#CFE3D6] text-[#355A44]' },
  override: { label: '临时覆盖中', tone: 'bg-[#FCEEE8] border-[#F3D8CC] text-[#B35B3D]' },
  cached: { label: '缓存回退', tone: 'bg-[#FAF7F2] border-[#E4DACB] text-[#6E6259]' },
  idle: { label: '未启用', tone: 'bg-[#FAF7F2] border-[#E4DACB] text-[#6E6259]' },
};

const ERROR_FALLBACK = '加载当地天气失败';

/**
 * Town-wide local weather card (Settings -> World & Map workspace family).
 *
 * Renders one sibling card in the same visual family as the world/map workbench cards:
 * an on/off switch, an IME-safe city search, a live condition preview with the 4-hour-point
 * feels-like curve, and a collapsible 2A temporary override form.
 */
export function LocalWeatherCard() {
  const pushToast = useAppStore((s) => s.pushToast);
  const pushApiError = useAppStore((s) => s.pushApiError);

  const idPrefix = useId();
  const [data, setData] = useState<LocalWeatherResponse | null>(null);
  const [pending, setPending] = useState<WeatherAction | null>('load');
  const loading = pending === 'load';
  const savingToggle = pending === 'toggle';
  const [query, setQuery] = useState('');
  const [searching, setSearching] = useState(false);
  const [searchError, setSearchError] = useState<string | null>(null);
  const [searchResults, setSearchResults] = useState<WeatherLocation[]>([]);
  const [searchedQuery, setSearchedQuery] = useState('');
  const selectingCity = pending === 'select';
  const refreshing = pending === 'refresh';

  const [overrideCondition, setOverrideCondition] = useState('clear');
  const [overrideTemp, setOverrideTemp] = useState(20);
  const [overrideDuration, setOverrideDuration] = useState('3h');
  const applyingOverride = pending === 'apply';
  const clearingOverride = pending === 'clear';

  const searchSeqRef = useRef(0);
  const composingRef = useRef(false);
  const requestSeqRef = useRef(0);

  const requestWeather = useCallback(async (
    action: WeatherAction,
    request: () => Promise<LocalWeatherResponse>,
    errorMessage: string,
    onSuccess?: (res: LocalWeatherResponse) => void,
  ) => {
    const seq = ++requestSeqRef.current;
    setPending(action);
    try {
      const res = await request();
      if (seq !== requestSeqRef.current) return;
      setData(res);
      onSuccess?.(res);
    } catch (err) {
      if (seq !== requestSeqRef.current) return;
      pushApiError(err, errorMessage);
    } finally {
      if (seq === requestSeqRef.current) setPending(null);
    }
  }, [pushApiError]);

  const loadWeather = useCallback(() =>
    requestWeather('load', () => api.getLocalWeather(), ERROR_FALLBACK), [requestWeather]);

  useEffect(() => {
    void loadWeather();
    return () => { ++requestSeqRef.current; };
  }, [loadWeather]);

  const config = data?.config ?? null;
  const effective = data?.effective ?? data?.snapshot ?? null;
  const enabled = Boolean(config?.enabled);
  const location = config?.location ?? effective?.location ?? null;
  const status = resolveEffectiveStatus(effective);
  const overrideActive = effective?.mode === 'override';
  const expiresAt = effective?.override?.expires_at;
  const updating = pending !== null && pending !== 'load';

  useEffect(() => {
    // Recheck the deadline after a user action rather than superseding its response.
    if (!overrideActive || !expiresAt || updating) return;
    const deadline = Date.parse(expiresAt);
    if (!Number.isFinite(deadline)) return;
    const maxDelay = 24 * 60 * 60 * 1000;
    let timer: ReturnType<typeof setTimeout>;
    const schedule = () => {
      const remaining = Math.max(0, deadline - Date.now());
      timer = setTimeout(() => {
        if (Date.now() < deadline) schedule();
        else void loadWeather();
      }, Math.min(remaining, maxDelay));
    };
    schedule();
    return () => clearTimeout(timer);
  }, [overrideActive, expiresAt, updating, loadWeather]);

  const handleToggleEnabled = (next: boolean) => requestWeather(
    'toggle',
    () => api.updateLocalWeatherConfig({ enabled: next }),
    '更新当地天气开关失败',
    () => pushToast({
      type: 'success',
      message: next ? '已启用当地真实天气' : '已停用当地真实天气',
    }),
  );

  const runCitySearch = async () => {
    const clean = query.trim();
    if (!clean) {
      setSearchResults([]);
      setSearchedQuery('');
      setSearchError('请输入城市名称，例如「杭州」或「Tokyo」');
      return;
    }
    const seq = ++searchSeqRef.current;
    setSearching(true);
    setSearchError(null);
    try {
      const res = await api.searchWeatherCities(clean);
      if (seq !== searchSeqRef.current) return;
      setSearchResults(res.results);
      setSearchedQuery(clean);
      if (res.results.length === 0) {
        setSearchError(`未找到与「${clean}」匹配的城市`);
      }
    } catch (err) {
      if (seq !== searchSeqRef.current) return;
      setSearchResults([]);
      setSearchedQuery(clean);
      pushApiError(err, '搜索城市失败');
    } finally {
      if (seq === searchSeqRef.current) setSearching(false);
    }
  };

  const handleSearchSubmit = (e: FormEvent) => {
    e.preventDefault();
    if (composingRef.current) return;
    void runCitySearch();
  };

  /** Modern Web Guidance: never submit while an IME composition session is active. */
  const handleSearchKeyDown = (e: KeyboardEvent<HTMLInputElement>) => {
    if (e.key !== 'Enter') return;
    if (composingRef.current || e.nativeEvent.isComposing || e.keyCode === 229) return;
    e.preventDefault();
    void runCitySearch();
  };

  const handleSelectCity = (city: WeatherLocation) => requestWeather(
    'select',
    () => api.updateLocalWeatherConfig({ enabled: true, location: city }),
    '保存天气城市失败',
    () => {
      setSearchResults([]);
      setSearchedQuery('');
      setQuery('');
      pushToast({ type: 'success', message: `已将当地天气定位到「${city.display_name}」` });
    },
  );

  const handleRefresh = () => requestWeather(
    'refresh',
    () => api.refreshLocalWeather(),
    '刷新当地天气失败',
    () => pushToast({ type: 'success', message: '已刷新当地天气实况' }),
  );

  const handleApplyOverride = () => {
    const preset =
      WEATHER_OVERRIDE_PRESETS.find((p) => p.key === overrideCondition) ??
      WEATHER_OVERRIDE_PRESETS[0];
    return requestWeather(
      'apply',
      () => api.setLocalWeatherOverride({
        condition: preset.condition,
        weather_code: preset.weather_code,
        temperature_c: clampTemp(overrideTemp),
        label: preset.label,
        preset: preset.key,
        duration: overrideDuration,
      }),
      '应用临时天气覆盖失败',
      () => pushToast({ type: 'success', message: `已应用临时天气覆盖：${preset.label}` }),
    );
  };

  const handleClearOverride = () => requestWeather(
    'clear',
    () => api.clearLocalWeatherOverride(),
    '清除临时覆盖失败',
    (res) => pushToast({
      type: 'success',
      message: res.effective?.mode === 'real' ? '已恢复真实天气' : '已清除临时覆盖',
    }),
  );

  const WeatherIcon = resolveWeatherIcon(effective?.weather_code ?? null, effective?.is_day ?? true);
  const statusMeta = STATUS_META[status];

  const curve = effective?.today ?? null;

  return (
    <section
      data-testid="local-weather-card"
      className="bg-white border border-[#E8E0D5] rounded-3xl p-5 sm:p-6 space-y-4 shadow-[0_2px_14px_rgba(44,37,32,0.04)]"
    >
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="min-w-0">
          <h2 className="text-base font-semibold text-[#2C2520] flex items-center gap-2">
            <CloudSun className="w-4 h-4 text-[#C86D4E] shrink-0" aria-hidden="true" />
            <span>当地真实天气</span>
            <span className="px-2 py-0.5 rounded-full bg-[#FAF7F2] border border-[#E4DACB] text-[10px] font-medium text-[#6E6259]">
              全镇共享 · 免 Key
            </span>
          </h2>
          <p className="text-xs text-[#6E6259] mt-0.5 leading-relaxed">
            全镇全局生效、不随世界切换，默认免 Key 接入 Open-Meteo，自动联动小镇地图微效、聊天语境与角色衣橱增减外套
          </p>
        </div>

        <label className="min-h-[44px] inline-flex items-center gap-2 shrink-0 px-3 py-2 rounded-xl bg-[#FAF7F2] border border-[#E4DACB] text-xs font-medium text-[#534A43] cursor-pointer">
          <input
            type="checkbox"
            role="switch"
            aria-checked={enabled}
            data-testid="local-weather-enabled-switch"
            checked={enabled}
            disabled={savingToggle}
            onChange={(e) => void handleToggleEnabled(e.target.checked)}
            className={`w-4 h-4 accent-[#C86D4E] ${FOCUS_RING}`}
          />
          <span>启用当地真实天气</span>
        </label>
      </div>

      {loading && !data ? (
        <div className="space-y-3">
          <div className="h-11 w-full rounded-xl bg-[#FAF7F2] motion-safe:animate-pulse" />
          <div className="h-24 w-full rounded-2xl bg-[#FAF7F2] motion-safe:animate-pulse" />
        </div>
      ) : (
        <>
          {/* 顶部覆盖状态提示条（仅临时覆盖生效时展示） */}
          {overrideActive && (
            <div
              data-testid="local-weather-override-banner"
              className="flex flex-wrap items-center justify-between gap-2 rounded-2xl bg-[#FCEEE8] border border-[#F3D8CC] px-3.5 py-2.5"
            >
              <div className="min-w-0 text-[11px] text-[#B35B3D] leading-relaxed">
                <span className="font-semibold">临时覆盖生效中</span>
                {effective?.override?.label ? `：${effective.override.label}` : ''}
                {effective?.override?.temperature_c !== undefined
                  ? ` · ${formatTemp(effective.override.temperature_c)}`
                  : ''}
                {effective?.override?.expires_at
                  ? ` · 至 ${formatObservedAt(effective.override.expires_at)}`
                  : ''}
              </div>
              <button
                type="button"
                data-testid="local-weather-clear-override-btn"
                disabled={clearingOverride}
                onClick={() => void handleClearOverride()}
                className={`min-h-[36px] inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-white hover:bg-[#F5EFE6] border border-[#E4DACB] text-[11px] font-semibold text-[#B35B3D] disabled:opacity-55 cursor-pointer shrink-0 ${FOCUS_RING}`}
              >
                {clearingOverride ? (
                  <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin" aria-hidden="true" />
                ) : (
                  <RefreshCw className="w-3.5 h-3.5" aria-hidden="true" />
                )}
                <span>立即恢复真实天气</span>
              </button>
            </div>
          )}

          {/* 城市搜索（IME 安全） */}
          <form onSubmit={handleSearchSubmit} className="space-y-2.5">
            <label
              htmlFor={`${idPrefix}-city`}
              className="block text-xs font-medium text-[#6E6259]"
            >
              定位城市
            </label>
            <div className="flex flex-col sm:flex-row sm:items-stretch gap-2">
              <input
                id={`${idPrefix}-city`}
                type="search"
                data-testid="local-weather-city-input"
                autoComplete="off"
                value={query}
                placeholder="输入城市名，例如：杭州 / Tokyo"
                onChange={(e) => setQuery(e.target.value)}
                onCompositionStart={() => { composingRef.current = true; }}
                onCompositionEnd={() => { composingRef.current = false; }}
                onKeyDown={handleSearchKeyDown}
                className={INPUT_CLS}
              />
              <button
                type="submit"
                data-testid="local-weather-search-btn"
                disabled={searching}
                aria-busy={searching || undefined}
                className={`min-h-[44px] inline-flex items-center justify-center gap-1.5 px-4 py-2 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] disabled:opacity-55 text-white text-xs font-semibold cursor-pointer shrink-0 ${FOCUS_RING}`}
              >
                {searching ? (
                  <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin" aria-hidden="true" />
                ) : (
                  <Search className="w-3.5 h-3.5" aria-hidden="true" />
                )}
                <span>搜索</span>
              </button>
            </div>

            {location && (
              <p className="text-[11px] text-[#6E6259] inline-flex items-center gap-1.5">
                <MapPin className="w-3.5 h-3.5 text-[#5E836D] shrink-0" aria-hidden="true" />
                <span>
                  当前定位：{location.display_name || location.name}
                  {location.timezone ? ` · ${location.timezone}` : ''}
                </span>
              </p>
            )}

            {searchError && (
              <p
                role="status"
                data-testid="local-weather-search-hint"
                className="text-[11px] text-[#6E6259]"
              >
                {searchError}
              </p>
            )}

            {searchResults.length > 0 && (
              <ul
                data-testid="local-weather-city-results"
                className="rounded-2xl border border-[#E4DACB] bg-[#FAF7F2] divide-y divide-[#EFE8DC] overflow-hidden"
              >
                {searchResults.map((city, idx) => (
                  <li key={`${city.latitude}:${city.longitude}:${idx}`}>
                    <button
                      type="button"
                      data-testid={`local-weather-city-option-${idx}`}
                      disabled={selectingCity}
                      onClick={() => void handleSelectCity(city)}
                      className={`w-full min-h-[44px] flex flex-wrap items-center gap-x-2 gap-y-1 px-3.5 py-2 text-left text-xs text-[#2C2520] hover:bg-white disabled:opacity-55 cursor-pointer motion-safe:transition-colors ${FOCUS_RING}`}
                    >
                      <span className="font-semibold">{city.name}</span>
                      {city.admin1 && <span className="text-[#6E6259]">· {city.admin1}</span>}
                      {city.country && <span className="text-[#6E6259]">· {city.country}</span>}
                      {city.timezone && (
                        <span className="text-[11px] text-[#7C7066] font-mono">
                          · {city.timezone}
                        </span>
                      )}
                    </button>
                  </li>
                ))}
              </ul>
            )}
            {searchResults.length === 0 && searchedQuery && !searchError && (
              <p className="text-[11px] text-[#6E6259]">没有候选城市。</p>
            )}
          </form>

          {/* 当前实况预览区：启用且已选城市时展示 */}
          {enabled && location && effective && (
            <div className="rounded-2xl bg-[#FAF7F2] border border-[#E4DACB] p-4 space-y-3.5">
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div className="flex items-center gap-3 min-w-0">
                  <WeatherIcon className="w-9 h-9 text-[#C86D4E] shrink-0" aria-hidden="true" />
                  <div className="min-w-0">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="text-lg font-bold text-[#2C2520]">
                        {formatTemp(effective.temperature_c)}
                      </span>
                      <span className="text-xs text-[#534A43]">
                        {effective.text || effective.condition || '当前天气'}
                      </span>
                      <span
                        className={`px-2 py-0.5 rounded-full border text-[10px] font-semibold ${statusMeta.tone}`}
                      >
                        {statusMeta.label}
                      </span>
                    </div>
                    <p className="text-[11px] text-[#6E6259] mt-1 inline-flex flex-wrap items-center gap-x-2 gap-y-0.5">
                      <span className="inline-flex items-center gap-1">
                        <Thermometer className="w-3 h-3" aria-hidden="true" />
                        体感 {formatTemp(effective.feels_like_c)}
                      </span>
                      {curve && (
                        <span>
                          今日 {formatTemp(curve.min_c)} ~ {formatTemp(curve.max_c)}
                        </span>
                      )}
                    </p>
                  </div>
                </div>

                <button
                  type="button"
                  data-testid="local-weather-refresh-btn"
                  disabled={refreshing}
                  onClick={() => void handleRefresh()}
                  className={`min-h-[38px] inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-white hover:bg-[#F5EFE6] border border-[#E4DACB] text-[11px] font-medium text-[#534A43] disabled:opacity-55 cursor-pointer shrink-0 ${FOCUS_RING}`}
                >
                  {refreshing ? (
                    <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin" aria-hidden="true" />
                  ) : (
                    <RefreshCw className="w-3.5 h-3.5" aria-hidden="true" />
                  )}
                  <span>立即刷新</span>
                </button>
              </div>

              <div className="text-[11px] text-[#6E6259] space-y-0.5">
                {curve && curve.peak_rain_probability_pct > 0 && (
                  <p>今日最高降雨概率 {Math.round(curve.peak_rain_probability_pct)}%</p>
                )}
                {curve && curve.next_2h_rain_probability_pct > 0 && (
                  <p>未来 2 小时降雨概率 {Math.round(curve.next_2h_rain_probability_pct)}%</p>
                )}
                <p>更新时间：{formatObservedAt(effective.observed_at ?? effective.fetched_at)}</p>
              </div>

              {curve && <WeatherDayCurve curve={curve} />}

              <p className="text-[11px] text-[#6E6259] leading-relaxed pt-2 border-t border-[#EFE8DC]">
                已开启 AI 自主穿搭的角色将按早晚温差自动脱下/原样穿回外套（静默执行，手配与锁定优先）；普通衣橱角色按真实体感温度选衣。
              </p>
            </div>
          )}

          {enabled && !location && (
            <p className="text-[11px] text-[#6E6259]">
              尚未选择城市，请先搜索并选择一个城市以获取当地真实天气。
            </p>
          )}

          {enabled && location && !effective && (
            <p className="text-[11px] text-[#6E6259]">
              尚未获取到当地天气实况，请点击「立即刷新」重试。
            </p>
          )}

          {enabled && location && effective && effective.last_error && (
            <p className="text-[11px] text-[#6E6259]">
              最近一次拉取失败（{effective.last_error}），当前展示的是缓存数据，稍后会自动重试。
            </p>
          )}

          {/* 折叠区：临时覆盖天气（剧情 / 调试） */}
          <details
            data-testid="local-weather-override-details"
            className="rounded-2xl bg-[#FAF7F2] border border-[#E4DACB] p-4 open:bg-[#FFFDFA]"
          >
            <summary
              className={`cursor-pointer text-xs font-semibold text-[#2C2520] min-h-[36px] flex items-center ${FOCUS_RING}`}
            >
              临时覆盖天气（剧情 / 调试）
            </summary>

            <div className="mt-3.5 space-y-3">
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                <div className="min-w-0">
                  <label
                    htmlFor={`${idPrefix}-ov-cond`}
                    className="block text-[11px] font-medium text-[#6E6259] mb-1"
                  >
                    天气类型
                  </label>
                  <select
                    id={`${idPrefix}-ov-cond`}
                    data-testid="local-weather-override-condition"
                    value={overrideCondition}
                    onChange={(e) => setOverrideCondition(e.target.value)}
                    className={INPUT_CLS}
                  >
                    {WEATHER_OVERRIDE_PRESETS.map((preset) => (
                      <option key={preset.key} value={preset.key}>
                        {preset.label}
                      </option>
                    ))}
                  </select>
                </div>

                <div className="min-w-0">
                  <label
                    htmlFor={`${idPrefix}-ov-dur`}
                    className="block text-[11px] font-medium text-[#6E6259] mb-1"
                  >
                    持续时长
                  </label>
                  <select
                    id={`${idPrefix}-ov-dur`}
                    data-testid="local-weather-override-duration"
                    value={overrideDuration}
                    onChange={(e) => setOverrideDuration(e.target.value)}
                    className={INPUT_CLS}
                  >
                    {WEATHER_OVERRIDE_DURATIONS.map((opt) => (
                      <option key={opt.value} value={opt.value}>
                        {opt.label}
                      </option>
                    ))}
                  </select>
                </div>
              </div>

              <div className="min-w-0">
                <label
                  htmlFor={`${idPrefix}-ov-temp`}
                  className="block text-[11px] font-medium text-[#6E6259] mb-1"
                >
                  温度（°C，{WEATHER_TEMP_MIN} ~ {WEATHER_TEMP_MAX}）
                </label>
                <div className="flex items-center gap-3">
                  <input
                    type="range"
                    aria-label="临时覆盖温度滑块"
                    min={WEATHER_TEMP_MIN}
                    max={WEATHER_TEMP_MAX}
                    step={1}
                    value={clampTemp(overrideTemp)}
                    onChange={(e) => setOverrideTemp(clampTemp(Number(e.target.value)))}
                    className={`min-w-[100px] flex-1 accent-[#C86D4E] cursor-pointer ${FOCUS_RING}`}
                  />
                  <input
                    id={`${idPrefix}-ov-temp`}
                    type="number"
                    data-testid="local-weather-override-temp"
                    min={WEATHER_TEMP_MIN}
                    max={WEATHER_TEMP_MAX}
                    step={1}
                    value={clampTemp(overrideTemp)}
                    onChange={(e) => setOverrideTemp(clampTemp(Number(e.target.value)))}
                    className="w-20 min-h-[44px] px-2 py-1 rounded-xl bg-white border border-[#E4DACB] font-mono text-xs text-[#2C2520] focus:border-[#C86D4E] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#B35B3D]"
                  />
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  data-testid="local-weather-apply-override-btn"
                  disabled={applyingOverride}
                  onClick={() => void handleApplyOverride()}
                  className={`min-h-[44px] inline-flex items-center gap-1.5 px-4 py-2 rounded-xl bg-[#C86D4E] hover:bg-[#B35B3D] disabled:opacity-55 text-white text-xs font-semibold cursor-pointer ${FOCUS_RING}`}
                >
                  {applyingOverride ? (
                    <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin" aria-hidden="true" />
                  ) : (
                    <Cloud className="w-3.5 h-3.5" aria-hidden="true" />
                  )}
                  <span>应用临时覆盖</span>
                </button>

                {overrideActive && (
                  <button
                    type="button"
                    data-testid="local-weather-restore-btn"
                    disabled={clearingOverride}
                    onClick={() => void handleClearOverride()}
                    className={`min-h-[44px] inline-flex items-center gap-1.5 px-4 py-2 rounded-xl bg-white hover:bg-[#F5EFE6] border border-[#E4DACB] disabled:opacity-55 text-xs font-medium text-[#534A43] cursor-pointer ${FOCUS_RING}`}
                  >
                    <RefreshCw className="w-3.5 h-3.5" aria-hidden="true" />
                    <span>恢复真实天气</span>
                  </button>
                )}
              </div>
            </div>
          </details>
        </>
      )}
    </section>
  );
}

/** 4-hour-point feels-like temperature bar: morning / noon / evening / night. */
function WeatherDayCurve({
  curve,
}: {
  curve: NonNullable<WeatherEffectiveView['today']>;
}) {
  const points: Array<{ label: string; value: number }> = [
    { label: '早晨', value: curve.morning_feels_c },
    { label: '中午', value: curve.noon_feels_c },
    { label: '傍晚', value: curve.evening_feels_c },
    { label: '夜间', value: curve.night_feels_c },
  ];
  const values = points.map((p) => p.value);
  const minV = Math.min(...values);
  const maxV = Math.max(...values);
  const span = maxV - minV;

  return (
    <div data-testid="local-weather-day-curve" className="space-y-1.5">
      <div className="flex items-end gap-2">
        {points.map((p) => {
          const ratio = span > 0 ? (p.value - minV) / span : 0.5;
          const heightPct = 26 + ratio * 74;
          return (
            <div key={p.label} className="flex-1 min-w-0 flex flex-col items-center gap-1">
              <span className="text-[10px] font-mono text-[#6E6259]">{formatTemp(p.value)}</span>
              <div className="w-full h-14 flex items-end rounded-lg bg-[#E8E0D5] overflow-hidden">
                <div
                  className="w-full rounded-t-lg bg-[#C86D4E]"
                  style={{ height: `${heightPct}%` }}
                />
              </div>
              <span className="text-[10px] text-[#6E6259]">{p.label}</span>
            </div>
          );
        })}
      </div>
    </div>
  );
}

export default LocalWeatherCard;
