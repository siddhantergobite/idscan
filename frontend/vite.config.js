import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig({
  // set VITE_BASE=/TextExtraction/ when building for a sub-path of another domain
  base: process.env.VITE_BASE || '/',
  plugins: [react()],
  server: {
    host: '127.0.0.1',
    strictPort: true,
    proxy: {
      '/api': 'http://127.0.0.1:4173',
    },
  },
  preview: {
    host: '127.0.0.1',
    strictPort: true,
  },
});
