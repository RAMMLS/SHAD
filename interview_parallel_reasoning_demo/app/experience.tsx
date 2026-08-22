"use client";

import { useEffect, useState } from "react";
import { Dashboard } from "./dashboard";
import { ParallelDemo } from "./parallel-demo";

type Tab = "visualization" | "dashboard";

function tabFromHash(): Tab {
  return window.location.hash === "#dashboard" ? "dashboard" : "visualization";
}

export function Experience() {
  const [tab, setTab] = useState<Tab>("visualization");

  useEffect(() => {
    const sync = () => setTab(tabFromHash());
    sync();
    window.addEventListener("hashchange", sync);
    return () => window.removeEventListener("hashchange", sync);
  }, []);

  function select(next: Tab) {
    window.location.hash = next === "dashboard" ? "dashboard" : "visualization";
    setTab(next);
  }

  return (
    <div className={`site-shell site-shell-${tab}`}>
      <nav className="section-tabs" aria-label="Разделы сайта">
        <button type="button" className={tab === "visualization" ? "selected" : ""} aria-current={tab === "visualization" ? "page" : undefined} onClick={() => select("visualization")}>визуализация</button>
        <button type="button" className={tab === "dashboard" ? "selected" : ""} aria-current={tab === "dashboard" ? "page" : undefined} onClick={() => select("dashboard")}>метрики</button>
      </nav>
      {tab === "visualization" ? <ParallelDemo /> : <Dashboard />}
    </div>
  );
}
