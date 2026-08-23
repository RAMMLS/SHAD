"use client";

import { useEffect, useState } from "react";
import { Dashboard } from "./dashboard";
import { DecisionScenario } from "./decision-scenario";
import { ParallelDemo } from "./parallel-demo";

type Tab = "visualization" | "scenario" | "dashboard";

function tabFromHash(): Tab {
  if (window.location.hash === "#scenario") return "scenario";
  if (window.location.hash === "#dashboard") return "dashboard";
  return "visualization";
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
    window.location.hash = next;
    setTab(next);
  }

  const content = tab === "visualization"
    ? <ParallelDemo />
    : tab === "scenario"
      ? <DecisionScenario />
      : <Dashboard />;

  return (
    <div className={`site-shell site-shell-${tab}`}>
      <nav className="section-tabs" aria-label="Разделы сайта">
        <button type="button" className={tab === "visualization" ? "selected" : ""} aria-current={tab === "visualization" ? "page" : undefined} onClick={() => select("visualization")}>визуализация</button>
        <button type="button" className={tab === "scenario" ? "selected" : ""} aria-current={tab === "scenario" ? "page" : undefined} onClick={() => select("scenario")}>сценарий</button>
        <button type="button" className={tab === "dashboard" ? "selected" : ""} aria-current={tab === "dashboard" ? "page" : undefined} onClick={() => select("dashboard")}>метрики</button>
      </nav>
      {content}
    </div>
  );
}
