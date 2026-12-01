import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// Tailscale MagicDNS names end in .ts.net — allow them so `tailscale serve` can proxy the app.
const allowedHosts = ['localhost', '.ts.net', ...(process.env.DOZEN_HOSTS?.split(',') ?? [])];

export default defineConfig({
  base: './', // relative paths: works at / or under any sub-path
  plugins: [react()],
  server: { allowedHosts, port: 5173 },
  preview: { allowedHosts, port: 4173 },
});
