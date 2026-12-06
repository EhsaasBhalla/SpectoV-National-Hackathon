import { createContext } from "react";

const GLOBAL_KEY = "__INFERA_CONTEXT_SINGLETON__";

/**
 * Keep one Context instance across Vite Fast Refresh / HMR reloads
 * so hooks never read null from a re-instantiated context module.
 */
export const InferaContext =
  globalThis[GLOBAL_KEY] || (globalThis[GLOBAL_KEY] = createContext(null));
