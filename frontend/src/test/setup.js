import "@testing-library/jest-dom/vitest";
import { cleanup } from "@testing-library/react";
import { afterEach } from "vitest";

// JSDOM overrides global AbortController with its own class, which Node's native Request rejects in React Router v7 navigations.
if (typeof globalThis.Request === "function") {
  const NativeRequest = globalThis.Request;
  globalThis.Request = class extends NativeRequest {
    constructor(input, init) {
      if (init && "signal" in init) {
        const { signal: _dropJsdomSignal, ...rest } = init;
        super(input, rest);
      } else {
        super(input, init);
      }
    }
  };
}

if (typeof window !== "undefined") {
  window.scrollTo = () => {};
}

afterEach(() => {
  cleanup();
});
