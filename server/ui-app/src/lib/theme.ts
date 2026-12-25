import { useEffect, useState } from "react";

export type ColorSchemePref = "system" | "light" | "dark";

const STORAGE_KEY = "color-scheme";

function readStoredPref(): ColorSchemePref {
  try {
    const val = localStorage.getItem(STORAGE_KEY);
    if (val === "dark" || val === "light") return val;
  } catch {
    // ignore restricted storage
  }
  return "system";
}

function applyMetaColorScheme(pref: ColorSchemePref): void {
  const meta = document.querySelector('meta[name="color-scheme"]');
  const content = pref === "system" ? "light dark" : pref;
  if (meta) {
    meta.setAttribute("content", content);
  }
}

export function setColorSchemePreference(pref: ColorSchemePref): void {
  try {
    if (pref === "system") {
      localStorage.removeItem(STORAGE_KEY);
    } else {
      localStorage.setItem(STORAGE_KEY, pref);
    }
  } catch {
    // ignore restricted storage
  }
  applyMetaColorScheme(pref);
  window.dispatchEvent(new CustomEvent("studio:color-scheme-change", { detail: pref }));
}

export function useColorScheme(): {
  pref: ColorSchemePref;
  resolved: "light" | "dark";
  setPref: (next: ColorSchemePref) => void;
  toggle: () => void;
} {
  const [pref, setPrefState] = useState<ColorSchemePref>(() => readStoredPref());
  const [systemDark, setSystemDark] = useState<boolean>(() =>
    typeof window !== "undefined" ? window.matchMedia("(prefers-color-scheme: dark)").matches : true
  );

  useEffect(() => {
    const mq = window.matchMedia("(prefers-color-scheme: dark)");
    const onMq = (e: MediaQueryListEvent) => setSystemDark(e.matches);
    mq.addEventListener("change", onMq);

    const onStorage = (e: StorageEvent) => {
      if (e.key === STORAGE_KEY || e.key === null) {
        const next = readStoredPref();
        setPrefState(next);
        applyMetaColorScheme(next);
      }
    };
    const onLocal = (e: Event) => {
      const custom = e as CustomEvent<ColorSchemePref>;
      if (custom.detail) setPrefState(custom.detail);
    };
    window.addEventListener("storage", onStorage);
    window.addEventListener("studio:color-scheme-change", onLocal);
    return () => {
      mq.removeEventListener("change", onMq);
      window.removeEventListener("storage", onStorage);
      window.removeEventListener("studio:color-scheme-change", onLocal);
    };
  }, []);

  const resolved: "light" | "dark" = pref === "system" ? (systemDark ? "dark" : "light") : pref;

  const setPref = (next: ColorSchemePref) => {
    setPrefState(next);
    setColorSchemePreference(next);
  };

  // Two-state quick toggle per modern-web-guidance: toggling back to system preference clears storage.
  const toggle = () => {
    const target: "light" | "dark" = resolved === "dark" ? "light" : "dark";
    const systemResolved: "light" | "dark" = systemDark ? "dark" : "light";
    setPref(target === systemResolved ? "system" : target);
  };

  return { pref, resolved, setPref, toggle };
}
