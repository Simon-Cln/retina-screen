import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  // Set VITE_BASE when the site is served from a sub-path, as on GitHub Pages.
  base: process.env.VITE_BASE ?? "/",
  plugins: [react(), tailwindcss()],
  worker: { format: "es" },
  server: { proxy: { "/api": "http://localhost:8000" } },
});
