import { Navigate, createBrowserRouter } from "react-router-dom";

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
