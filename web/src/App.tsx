import { useEffect, useState } from "react";
import { NavLink, Navigate, Route, Routes } from "react-router-dom";
import { api } from "./api";
import Experiments from "./pages/Experiments";
import NewRun from "./pages/NewRun";

export default function App() {
  const [activeJobs, setActiveJobs] = useState(0);

  useEffect(() => {
    let alive = true;
    const poll = async () => {
      try {
        const s = await api.jobs();
        if (alive) setActiveJobs((s.current ? 1 : 0) + s.queued.length);
      } catch { /* server briefly unavailable */ }
    };
    poll();
    const t = setInterval(poll, 4000);
    return () => { alive = false; clearInterval(t); };
  }, []);

  return (
    <>
      <nav className="sidebar">
        <div className="brand">🌀 Gradient Flow Lab</div>
        <NavLink to="/experiments">Experiments</NavLink>
        <NavLink to="/new">
          <span>New run</span>
          {activeJobs > 0 && <span className="badge">{activeJobs}</span>}
        </NavLink>
      </nav>
      <main className="main">
        <Routes>
          <Route path="/experiments" element={<Experiments />} />
          <Route path="/new" element={<NewRun />} />
          <Route path="*" element={<Navigate to="/experiments" replace />} />
        </Routes>
      </main>
    </>
  );
}
