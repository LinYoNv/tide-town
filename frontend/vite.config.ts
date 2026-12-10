import { defineConfig, loadEnv } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

const REACT_VENDOR_RE =
  /\/node_modules\/(?:react|react-dom|scheduler|react-router|react-router-dom|zustand|use-sync-external-store)\//

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), '')
  const devApiProxy = env.VITE_DEV_API_PROXY?.trim() || 'http://127.0.0.1:8410'

  return {
    plugins: [react(), tailwindcss()],
    build: {
      rollupOptions: {
        output: {
          manualChunks(id) {
            const normalized = id.replace(/\\/g, '/')
            if (!normalized.includes('/node_modules/')) return undefined
            if (normalized.includes('/node_modules/lucide-react/')) {
              return 'icons-vendor'
            }
            if (REACT_VENDOR_RE.test(normalized)) {
              return 'react-vendor'
            }
            return undefined
          },
        },
      },
    },
    server: {
      host: '127.0.0.1',
      port: 15173,
      proxy: {
        '/api': {
          target: devApiProxy,
          changeOrigin: true,
          ws: true,
        },
      },
    },
  }
})
