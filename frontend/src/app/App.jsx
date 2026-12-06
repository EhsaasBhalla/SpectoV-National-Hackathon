import { useMemo } from "react";
import { RouterProvider } from "react-router-dom";

import { InferaProvider } from "../state/InferaContext.jsx";
import { createInferaRouter } from "./router.jsx";

export function App({ router }) {
  const activeRouter = useMemo(() => router || createInferaRouter(), [router]);
  return (
    <InferaProvider>
      <RouterProvider router={activeRouter} />
    </InferaProvider>
  );
}
