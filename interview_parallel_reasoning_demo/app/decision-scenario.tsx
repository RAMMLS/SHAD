"use client";

import { useCallback, useEffect, useRef, useState, type CSSProperties } from "react";

type Mode = "parallel" | "serial";
type Segment = [number, number];

type ScenarioTiming = {
  total: number;
  context: Segment;
  taxi: Segment;
  rail: Segment;
  decision: Segment;
};

const SCENARIO_TIMINGS: Record<Mode, ScenarioTiming> = {
  parallel: {
    total: 11.4,
    context: [0, 1.8],
    taxi: [1.8, 7.1],
    rail: [1.8, 8.3],
    decision: [8.3, 11.4],
  },
  serial: {
    total: 16.9,
    context: [0, 1.8],
    taxi: [1.8, 7.1],
    rail: [7.1, 13.8],
    decision: [13.8, 16.9],
  },
};

const TICKS = [
  { label: "17:12", left: 0 },
  { label: "17:45", left: 22 },
  { label: "18:20", left: 45 },
  { label: "19:00", left: 72 },
  { label: "19:40", left: 100 },
];

function clamp(value: number, min: number, max: number) {
  return Math.min(Math.max(value, min), max);
}

function progressOf(segment: Segment, elapsed: number) {
  return clamp((elapsed - segment[0]) / (segment[1] - segment[0]), 0, 1);
}

function stateOf(segment: Segment, elapsed: number) {
  if (elapsed < segment[0]) return "waiting";
  if (elapsed < segment[1]) return "active";
  return "complete";
}

function visibleAt(progress: number, threshold: number) {
  return progress >= threshold ? "scenario-visible" : "scenario-hidden";
}

export function DecisionScenario() {
  const [mode, setMode] = useState<Mode>("parallel");
  const [elapsed, setElapsed] = useState(0);
  const [speed, setSpeed] = useState(1);
  const [playing, setPlaying] = useState(false);
  const rafRef = useRef<number | null>(null);

  const timing = SCENARIO_TIMINGS[mode];
  const contextProgress = progressOf(timing.context, elapsed);
  const taxiProgress = progressOf(timing.taxi, elapsed);
  const railProgress = progressOf(timing.rail, elapsed);
  const decisionProgress = progressOf(timing.decision, elapsed);
  const phase = elapsed < timing.context[1]
    ? "условие: успеть до закрытия посадки"
    : elapsed < timing.decision[0]
      ? mode === "parallel" ? "оба маршрута проверяются одновременно" : "маршруты проверяются по очереди"
      : "сравнение закончено — собираем одно решение";

  useEffect(() => {
    if (!playing) return;
    let previous = performance.now();

    const frame = (now: number) => {
      const delta = Math.min((now - previous) / 1000, 0.1);
      previous = now;
      setElapsed((current) => {
        const next = Math.min(current + delta * speed, timing.total);
        if (next >= timing.total) window.setTimeout(() => setPlaying(false), 0);
        return next;
      });
      rafRef.current = requestAnimationFrame(frame);
    };

    rafRef.current = requestAnimationFrame(frame);
    return () => {
      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
    };
  }, [playing, speed, timing.total]);

  const reset = useCallback(() => {
    setPlaying(false);
    setElapsed(0);
  }, []);

  const togglePlay = useCallback(() => {
    setElapsed((current) => current >= timing.total ? 0 : current);
    setPlaying((current) => !current);
  }, [timing.total]);

  function changeMode(nextMode: Mode) {
    setMode(nextMode);
    setPlaying(false);
    setElapsed(0);
  }

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.target instanceof HTMLInputElement || event.target instanceof HTMLButtonElement) return;
      if (event.code === "Space") {
        event.preventDefault();
        togglePlay();
      } else if (event.key.toLowerCase() === "r") {
        reset();
      }
    };
    document.addEventListener("keydown", onKeyDown);
    return () => document.removeEventListener("keydown", onKeyDown);
  }, [reset, togglePlay]);

  const taxiStyle = { "--journey-progress": `${taxiProgress * 61}%` } as CSSProperties;
  const railStyle = { "--journey-progress": `${railProgress * 57}%` } as CSSProperties;

  return (
    <main className="decision-scenario" data-mode={mode}>
      <div className="scenario-meta" aria-hidden="true">
        <span>два будущих</span>
        <span>{mode === "parallel" ? "одновременно" : "по очереди"}</span>
        <time>{elapsed.toFixed(1)} / {timing.total.toFixed(1)}</time>
      </div>

      <section className="future-stage" aria-label="Жизненный пример параллельного мышления: выбор пути в аэропорт">
        <div className="scenario-heading">
          <span>жизненный пример Parallel-R1</span>
          <strong>как успеть на рейс</strong>
          <small>две ветви отдельно оценивают время и риск</small>
        </div>
        <header className={`scenario-brief ${stateOf(timing.context, elapsed)}`}>
          <div>
            <span>сейчас</span>
            <strong>17:12</strong>
          </div>
          <p style={{ opacity: 0.65 + contextProgress * 0.35 }}>
            дождь <i /> час пик
          </p>
          <div>
            <span>рейс</span>
            <strong>19:40</strong>
          </div>
        </header>

        <div className="future-ruler" aria-hidden="true">
          {TICKS.map((tick) => (
            <span key={tick.label} style={{ left: `${tick.left}%` }}>{tick.label}</span>
          ))}
          <i className="boarding-cutoff" />
          <b>посадка закрывается</b>
        </div>

        <div className={`future-lanes ${stateOf(timing.context, elapsed)}`}>
          <article className={`future-lane taxi-future ${stateOf(timing.taxi, elapsed)}`} style={taxiStyle}>
            <header>
              <div><span>будущее А</span><strong>такси</strong></div>
              <time className={visibleAt(taxiProgress, 0.72)}>18:42 <small>± 26 мин</small></time>
            </header>
            <div className="future-track">
              <i className="track-base" />
              <i className="track-progress" />
              <i className={`uncertainty-window ${visibleAt(taxiProgress, 0.64)}`} />
              <span className={`route-mark start-mark ${visibleAt(taxiProgress, 0.05)}`}>вызов</span>
              <span className={`route-mark city-mark ${visibleAt(taxiProgress, 0.38)}`}>центр</span>
              <span className={`route-mark arrival-mark ${visibleAt(taxiProgress, 0.76)}`}>терминал</span>
              <span className={`risk-mark ${visibleAt(taxiProgress, 0.82)}`}>риск опоздать</span>
            </div>
          </article>

          <article className={`future-lane rail-future ${stateOf(timing.rail, elapsed)}`} style={railStyle}>
            <header>
              <div><span>будущее Б</span><strong>метро + экспресс</strong></div>
              <time className={visibleAt(railProgress, 0.72)}>18:35 <small>± 6 мин</small></time>
            </header>
            <div className="future-track">
              <i className="track-base" />
              <i className="track-progress" />
              <i className={`uncertainty-window ${visibleAt(railProgress, 0.67)}`} />
              <span className={`route-mark start-mark ${visibleAt(railProgress, 0.05)}`}>метро</span>
              <span className={`route-mark transfer-mark ${visibleAt(railProgress, 0.34)}`}>вокзал</span>
              <span className={`route-mark express-mark ${visibleAt(railProgress, 0.48)}`}>экспресс</span>
              <span className={`route-mark arrival-mark ${visibleAt(railProgress, 0.78)}`}>терминал</span>
              <span className={`buffer-mark ${visibleAt(railProgress, 0.84)}`}>запас 25 мин</span>
            </div>
          </article>
        </div>

        <div className="scenario-phase" aria-live="polite"><span>сейчас</span><strong>{phase}</strong></div>
        <div className={`scenario-decision ${stateOf(timing.decision, elapsed)}`} style={{ opacity: decisionProgress }} aria-live="polite">
          <span>&lt;Summary&gt;</span>
          <strong>метро → экспресс</strong>
          <small>такси — резерв до вокзала</small>
        </div>
      </section>

      <div className="scenario-transport">
        <div className="scenario-mode" role="group" aria-label="Режим сравнения будущих">
          <button type="button" className={mode === "parallel" ? "selected" : ""} aria-pressed={mode === "parallel"} onClick={() => changeMode("parallel")}>параллельно</button>
          <button type="button" className={mode === "serial" ? "selected" : ""} aria-pressed={mode === "serial"} onClick={() => changeMode("serial")}>последовательно</button>
        </div>
        <button className="scenario-reset" onClick={reset} type="button" aria-label="Сбросить сценарий">↺</button>
        <button className="scenario-play" onClick={togglePlay} type="button" aria-label={playing ? "Пауза" : "Запустить"}>{playing ? "Ⅱ" : "▶"}</button>
        <button className="scenario-speed" onClick={() => setSpeed((current) => current === 1 ? 1.8 : 1)} type="button" aria-label="Изменить скорость">{speed}×</button>
      </div>

      <input className="scenario-scrubber" type="range" min="0" max="1000" value={Math.round((elapsed / timing.total) * 1000)} onChange={(event) => { setPlaying(false); setElapsed((Number(event.target.value) / 1000) * timing.total); }} aria-label="Позиция сценария" />
    </main>
  );
}
