import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";

import { LogDrawer } from "./components/LogDrawer";
import { Sidebar } from "./components/Sidebar";
import { TopBar } from "./components/TopBar";
import { JobsProvider } from "./context/JobsContext";
import AudioLookView from "./views/AudioLook";
import CastingView from "./views/Casting";
import Dashboard from "./views/Dashboard";
import OutputView from "./views/Output";
import ProjectShell from "./views/ProjectShell";
import ScenesView from "./views/Scenes";

export default function App() {
  return (
    <JobsProvider>
      <BrowserRouter>
        <div className="flex min-h-screen bg-studio-bg">
          <Sidebar />
          <div className="flex min-h-screen flex-1 flex-col lg:pl-60">
            <TopBar />
            <main className="min-w-0 flex-1 px-5 py-5">
              <Routes>
                <Route path="/" element={<Dashboard />} />
                <Route path="/p/:projectId" element={<ProjectShell />}>
                  <Route index element={<Navigate replace to="cast" />} />
                  <Route path="cast" element={<CastingView />} />
                  <Route path="scenes" element={<ScenesView />} />
                  <Route path="av" element={<AudioLookView />} />
                  <Route path="output" element={<OutputView />} />
                </Route>
                <Route path="*" element={<Navigate replace to="/" />} />
              </Routes>
            </main>
          </div>
          <LogDrawer />
        </div>
      </BrowserRouter>
    </JobsProvider>
  );
}
