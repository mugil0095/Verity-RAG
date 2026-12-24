import react from '@vitejs/plugin-react'
import { defineConfig } from 'vitest/config'

// base './' keeps asset URLs relative, so one build works from any path (FastAPI serves it at /ui/).
// strictPort: the API only allows the dev server on :5173, so fail loudly if that port is taken.
export default defineConfig({
  base: './',
  plugins: [react()],
  server: { port: 5173, strictPort: true },
  test: {
    environment: 'jsdom',
    setupFiles: ['./src/test/setup.ts'],
    css: false,
  },
})
