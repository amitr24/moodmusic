/** Base URL for the FastAPI server (no trailing slash). */
export const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000"
).replace(/\/$/, "");

/** Offline demo with inert fixtures. Set by `npm run demo` through .env.demo. */
export const DEMO_MODE = import.meta.env.VITE_DEMO_MODE === "1";
