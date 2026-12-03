import { Navigate, createBrowserRouter } from "react-router-dom";

import { AppShell } from "../components/AppShell/AppShell.jsx";
import { LandingPage } from "../pages/LandingPage/LandingPage.jsx";
import { LoginPage } from "../pages/LoginPage/LoginPage.jsx";
import { SystemWorkbenchPage } from "../pages/SystemWorkbenchPage/SystemWorkbenchPage.jsx";
import { UpcomingModulePage } from "../pages/UpcomingModulePage/UpcomingModulePage.jsx";

export const routesConfig = [
  { path: "/", element: <LandingPage /> },
  { path: "/login", element: <LoginPage /> },
  {
    element: <AppShell />,
    children: [
      { path: "/overview", element: <SystemWorkbenchPage /> },
      {
        path: "/sensor-monitor",
        element: (
          <UpcomingModulePage
            title="Sensor Monitor"
            endpointHint="/api/v1/samples/{id}/preview/{rgb|thermal|lidar|radar|imu|gps}"
            summary="Dedicated 6-stream inspector for synchronized RGB, pseudo-color Thermal IR, LiDAR & Radar BEV scatter geometry, IMU sparklines, and GPS vectors."
          />
        ),
      },
      {
        path: "/failure-lab",
        element: (
          <UpcomingModulePage
            title="Failure Laboratory"
            endpointHint="POST /api/v1/inference/{sample_id}"
            summary="Interactive sensor dropout & seeded corruption lab comparing clean baseline vs. degraded counterfactual inference and gate redistribution."
          />
        ),
      },
      {
        path: "/provenance",
        element: (
          <UpcomingModulePage
            title="Evidence & Epistemic Provenance"
            endpointHint="GET /api/v1/provenance/{run_id}"
            summary="Strict OBSERVED vs. INFERRED vs. ABSTAINED ledger showing gate weights and sensor contributions per predicted class."
          />
        ),
      },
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
