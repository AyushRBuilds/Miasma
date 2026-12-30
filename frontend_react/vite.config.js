import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";
import { VitePWA } from "vite-plugin-pwa";

const escapeRegExp = (str) => str.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
const configuredApiOrigin = (process.env.VITE_API_URL || "").replace(/\/+$/, "");

// Match full request URLs because Workbox tests RegExp urlPatterns against url.href.
const apiUrlSources = [
  "https?://[^/]+/api(?:/|$)",
  "https?://(?:localhost|127\\.0\\.0\\.1):8000(?:/|$)",
  "https://[^/]+\\.onrender\\.com(?:/|$)",
];
if (configuredApiOrigin) {
  apiUrlSources.push(`${escapeRegExp(configuredApiOrigin)}(?:/|$)`);
}
const backendApiRegex = new RegExp(`^(?:${apiUrlSources.join("|")})`, "i");

export default defineConfig({
  plugins: [
    react(),
    tailwindcss(),
    VitePWA({
      registerType: "autoUpdate",
      manifest: false,
      filename: "sw.js",
      devOptions: {
        enabled: false,
      },
      workbox: {
        globPatterns: ["**/*.{js,css,html,ico,png,svg,webmanifest}"],
        navigateFallback: "/index.html",
        navigateFallbackDenylist: [/^\/api\//, /^\/manifest\.webmanifest$/, /^\/sw\.js$/],
        clientsClaim: true,
        skipWaiting: true,
        cleanupOutdatedCaches: true,
        runtimeCaching: [
          {
            // Never cache live air-quality telemetry or advisories; safe for Render Free cold starts.
            urlPattern: backendApiRegex,
            handler: "NetworkOnly",
          },
          {
            urlPattern: /^https:\/\/fonts\.googleapis\.com\//i,
            handler: "StaleWhileRevalidate",
            options: {
              cacheName: "google-fonts-stylesheets",
            },
          },
          {
            urlPattern: /^https:\/\/fonts\.gstatic\.com\//i,
            handler: "CacheFirst",
            options: {
              cacheName: "google-fonts-webfonts",
              expiration: {
                maxEntries: 30,
                maxAgeSeconds: 60 * 60 * 24 * 365,
              },
              cacheableResponse: {
                statuses: [0, 200],
              },
            },
          },
          {
            urlPattern: /^https:\/\/tile\.openstreetmap\.org\//i,
            handler: "StaleWhileRevalidate",
            options: {
              cacheName: "osm-map-tiles",
              expiration: {
                maxEntries: 120,
                maxAgeSeconds: 60 * 60 * 24 * 7,
              },
              cacheableResponse: {
                statuses: [0, 200],
              },
            },
          },
        ],
      },
    }),
  ],
  server: {
    port: 5173,
    host: true,
  },
  build: {
    rollupOptions: {
      output: {
        manualChunks: {
          "leaflet-vendor": ["leaflet", "react-leaflet"],
          "recharts-vendor": ["recharts"],
          "motion-vendor": ["framer-motion"],
        },
      },
    },
  },
});
