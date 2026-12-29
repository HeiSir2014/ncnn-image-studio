/// <reference types="vite/client" />

/**
 * Compile-time build target flag injected by Vite `define`:
 * - `true` in `vite.public.config.ts` (`dist-public`, physically strips all admin routes/APIs/chunks)
 * - `false` in `vite.config.ts` (`dist`, full admin Studio UI)
 */
declare const __PUBLIC_BUILD__: boolean;

interface Window {
  __STUDIO_PUBLIC_CONFIG__?: {
    brandName?: string;
    brandTagline?: string;
    gaId?: string;
    baiduId?: string;
    telemetryEnabled?: boolean;
  };
  dataLayer?: unknown[];
  gtag?: (...args: unknown[]) => void;
  _hmt?: unknown[][];
}
