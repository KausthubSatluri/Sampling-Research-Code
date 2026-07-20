import { useEffect, useState } from "react";
import { NavLink, Navigate, Route, Routes } from "react-router-dom";
import { api } from "./api";
import Experiments from "./pages/Experiments";
import NewRun from "./pages/NewRun";
import Sweeps from "./pages/Sweeps";
import NewSweep from "./pages/NewSweep";
import SweepDetail from "./pages/SweepDetail";

const GridIcon = () => (
  <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor"
       strokeWidth="2" strokeLinecap="round">
    <rect x="3" y="3" width="7" height="7" rx="1.5" /><rect x="14" y="3" width="7" height="7" rx="1.5" />
    <rect x="3" y="14" width="7" height="7" rx="1.5" /><rect x="14" y="14" width="7" height="7" rx="1.5" />
  </svg>
);

const SpiralIcon = () => (
  <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#16110d"
       strokeWidth="2.6" strokeLinecap="round">
    <path d="M12 3a9 9 0 1 0 9 9" /><path d="M12 8a4 4 0 1 0 4 4" />
  </svg>
);
const ChartIcon = () => (
  <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor"
       strokeWidth="2" strokeLinecap="round">
    <path d="M3 17l5-6 4 3 6-8" /><path d="M3 21h18" />
  </svg>
);
const PlusIcon = () => (
  <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor"
       strokeWidth="2" strokeLinecap="round">
    <path d="M12 5v14M5 12h14" />
  </svg>
);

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
        <div className="brand">
          <span className="brand-mark"><SpiralIcon /></span>
          Gradient Flow Lab
        </div>
        <NavLink to="/experiments"><ChartIcon />Experiments</NavLink>
        <NavLink to="/new">
          <PlusIcon />
          <span>New run</span>
          <span className="spacer" />
          {activeJobs > 0 && <span className="badge">{activeJobs}</span>}
        </NavLink>
        <NavLink to="/sweeps"><GridIcon />Sweeps</NavLink>
        <div className="foot">gradient flows · local</div>
      </nav>
      <main className="main">
        <Routes>
          <Route path="/experiments" element={<Experiments />} />
          <Route path="/new" element={<NewRun />} />
          <Route path="/sweeps" element={<Sweeps />} />
          <Route path="/sweeps/new" element={<NewSweep />} />
          <Route path="/sweeps/:slug" element={<SweepDetail />} />
          <Route path="*" element={<Navigate to="/experiments" replace />} />
        </Routes>
      </main>
    </>
  );
}
