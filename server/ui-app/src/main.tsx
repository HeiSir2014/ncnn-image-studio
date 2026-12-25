import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { App } from "./App";
import { tryRecoverFromChunkError } from "./lib/chunkRecovery";
import "./styles/tokens.css";

// Automatically reload once when Vite reports a stale hashed chunk after a new deploy
window.addEventListener("vite:preloadError", (event) => {
  if (tryRecoverFromChunkError()) {
    event.preventDefault();
  }
});

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      staleTime: 10_000,
      refetchOnWindowFocus: false,
    },
  },
});

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <QueryClientProvider client={queryClient}>
      <App />
    </QueryClientProvider>
  </StrictMode>
);
