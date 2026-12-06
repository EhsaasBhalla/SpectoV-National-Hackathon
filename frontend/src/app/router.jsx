import { Navigate, createBrowserRouter, useRouteError } from "react-router-dom";

import { AppShell } from "../components/AppShell/AppShell.jsx";
import { DiagnosticsPage } from "../pages/DiagnosticsPage/DiagnosticsPage.jsx";
import { EvaluationPage } from "../pages/EvaluationPage/EvaluationPage.jsx";
import { FailureLabPage } from "../pages/FailureLabPage/FailureLabPage.jsx";
import { LandingPage } from "../pages/LandingPage/LandingPage.jsx";
import { LoginPage } from "../pages/LoginPage/LoginPage.jsx";
import { ModelManagerPage } from "../pages/ModelManagerPage/ModelManagerPage.jsx";
import { OverviewPage } from "../pages/OverviewPage/OverviewPage.jsx";
import { ProfilesPage } from "../pages/ProfilesPage/ProfilesPage.jsx";
import { ProvenancePage } from "../pages/ProvenancePage/ProvenancePage.jsx";
import { RecoveryPage } from "../pages/RecoveryPage/RecoveryPage.jsx";
import { SensorMonitorPage } from "../pages/SensorMonitorPage/SensorMonitorPage.jsx";

function RouteErrorFallback() {
  const err = useRouteError();
  const message = err instanceof Error ? err.message : "An unexpected view error occurred.";
  return (
    <div style={{ padding: "32px", maxWidth: "680px", margin: "48px auto", fontFamily: "system-ui, sans-serif" }}>
      <h2 style={{ marginBottom: "8px" }}>INFERA View Recovery</h2>
      <p style={{ opacity: 0.85, marginBottom: "16px" }}>{message}</p>
      <button
        type="button"
        onClick={() => window.location.reload()}
        style={{ padding: "8px 14px", borderRadius: "6px", border: "1px solid currentColor", cursor: "pointer" }}
      >
        Reload Page
      </button>
    </div>
  );
}

export const routesConfig = [
  { path: "/", element: <LandingPage />, errorElement: <RouteErrorFallback /> },
  { path: "/login", element: <LoginPage />, errorElement: <RouteErrorFallback /> },
  {
    element: <AppShell />,
    errorElement: <RouteErrorFallback />,
    children: [
      { path: "/overview", element: <OverviewPage /> },
      { path: "/sensor-monitor", element: <SensorMonitorPage /> },
      { path: "/profiles", element: <ProfilesPage /> },
      { path: "/failure-lab", element: <FailureLabPage /> },
      { path: "/provenance", element: <ProvenancePage /> },
      { path: "/recovery", element: <RecoveryPage /> },
      { path: "/models", element: <ModelManagerPage /> },
      { path: "/evaluation", element: <EvaluationPage /> },
      { path: "/diagnostics", element: <DiagnosticsPage /> },
    ],
  },
  { path: "*", element: <Navigate to="/" replace /> },
];

export function createInferaRouter() {
  return createBrowserRouter(routesConfig);
}
