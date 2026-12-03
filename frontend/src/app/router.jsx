import { Navigate, createBrowserRouter } from "react-router-dom";

import { AppShell } from "../components/AppShell/AppShell.jsx";
import { FailureLabPage } from "../pages/FailureLabPage/FailureLabPage.jsx";
import { LandingPage } from "../pages/LandingPage/LandingPage.jsx";
import { LoginPage } from "../pages/LoginPage/LoginPage.jsx";
import { OverviewPage } from "../pages/OverviewPage/OverviewPage.jsx";
import { ProfilesPage } from "../pages/ProfilesPage/ProfilesPage.jsx";
import { ProvenancePage } from "../pages/ProvenancePage/ProvenancePage.jsx";
import { SensorMonitorPage } from "../pages/SensorMonitorPage/SensorMonitorPage.jsx";
import { UpcomingModulePage } from "../pages/UpcomingModulePage/UpcomingModulePage.jsx";

export const routesConfig = [
  { path: "/", element: <LandingPage /> },
  { path: "/login", element: <LoginPage /> },
  {
    element: <AppShell />,
    children: [
      { path: "/overview", element: <OverviewPage /> },
      { path: "/sensor-monitor", element: <SensorMonitorPage /> },
      { path: "/profiles", element: <ProfilesPage /> },
      { path: "/failure-lab", element: <FailureLabPage /> },
      { path: "/provenance", element: <ProvenancePage /> },
      {
        path: "/recovery",
        element: (
          <UpcomingModulePage
            title="Recovery Timeline"
            endpointHint="POST /api/v1/recovery/simulate"
            summary="Animated state-machine timeline visualizing MISSING/DEGRADED -> RECOVERING -> HEALTHY hysteresis ramp-ups over contiguous clips."
          />
        ),
      },
      {
        path: "/models",
        element: (
          <UpcomingModulePage
            title="Model Registry & Switcher"
            endpointHint="POST /api/v1/admin/models/{activate|refresh|rollback}"
            summary="Authenticated operator console for switching approved W&B/local artifacts and triggering instant or memory-safe rollback."
          />
        ),
      },
      {
        path: "/evaluation",
        element: (
          <UpcomingModulePage
            title="Evaluation & Calibration Dashboard"
            endpointHint="GET /api/v1/evaluation"
            summary="Held-out Core-3 vs. Exact-6 benchmarks, calibration ECE curves, selective abstention risk-coverage, and counterfactual modality deltas."
          />
        ),
      },
      {
        path: "/diagnostics",
        element: (
          <UpcomingModulePage
            title="System Diagnostics & Audit Trail"
            endpointHint="GET /api/v1/health & /api/v1/models/audit"
            summary="Runtime audit history, Neon PostgreSQL / SQLite connection state, deploy profile limits, and W&B offline fallback diagnostics."
          />
        ),
      },
    ],
  },
  { path: "*", element: <Navigate to="/" replace /> },
];

export function createInferaRouter() {
  return createBrowserRouter(routesConfig);
}
