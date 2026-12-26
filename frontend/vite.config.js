import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  // The backend only accepts port 5173, so fail instead of moving to another one.
  server: { port: 5173, strictPort: true },
})