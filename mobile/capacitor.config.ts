import type { CapacitorConfig } from '@capacitor/cli';

/**
 * 潮汐小镇 · Tide Town — Capacitor 8 Android 16 (API 36) configuration.
 *
 * - Reuses the static Vite SPA built at `../frontend/dist` (zero Web business rewrite).
 * - Uses Capacitor 8 built-in `SystemBars` plugin for mandatory Android 16 edge-to-edge
 *   (`insetsHandling: 'css'` + `initialViewportFitValueHint: 'cover'` paired with
 *   `viewport-fit=cover` and `env(safe-area-inset-*)` in `frontend/`).
 * - Network security boundary:
 *   - WebView origin defaults to `http://localhost` (`server.androidScheme: process.env.CAP_ANDROID_SCHEME || 'http'`),
 *     which remains a W3C Secure Context and is explicitly allowlisted in backend `cfg.cors_origins`.
 *     Using `http` avoids Android 16 Chromium WebView Mixed Content Autoupgrade silently upgrading
 *     `<img>` / `<audio>` subresources to `https://`, keeping both self-hosted HTTP LAN/VPN routes
 *     and HTTPS domain routes compatible. Set `CAP_ANDROID_SCHEME=https` for HTTPS-only servers.
 *   - Global `server.cleartext` / `android:usesCleartextTraffic="true"` is NEVER enabled.
 *     Android's OS-level `res/xml/network_security_config.xml`
 *     (`<base-config cleartextTrafficPermitted="false">`) enforces the hard boundary so cleartext
 *     is strictly confined to loopback hosts (`127.0.0.1`, `localhost`) plus any hosts explicitly
 *     injected at build time via `-PrpCleartextHosts` / `RP_TOWN_CLEARTEXT_HOSTS` / `rp.cleartextHosts`,
 *     while system-CA TLS stays mandatory for HTTPS domains and all other hosts.
 */
const config: CapacitorConfig = {
  appId: 'com.rptown.app',
  appName: '潮汐小镇',
  webDir: '../frontend/dist',
  backgroundColor: '#FAF7F2',
  loggingBehavior: 'production',
  server: {
    androidScheme: process.env.CAP_ANDROID_SCHEME || 'http',
    hostname: 'localhost',
  },
  android: {
    allowMixedContent: true,
    backgroundColor: '#FAF7F2',
    zoomEnabled: false,
  },
  plugins: {
    SystemBars: {
      insetsHandling: 'css',
      initialViewportFitValueHint: 'cover',
      style: 'LIGHT',
      hidden: false,
    },
  },
};

export default config;
