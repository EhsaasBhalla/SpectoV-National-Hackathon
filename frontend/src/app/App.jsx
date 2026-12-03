import { RouterProvider } from "react-router-dom";

import { InferaProvider } from "../state/InferaContext.jsx";
import { createInferaRouter } from "./router.jsx";

export function App({ router }) {
  const activeRouter = router || createInferaRouter();
  return (
    <InferaProvider>
      <RouterProvider router={activeRouter} />
    </InferaProvider>
  );
}
