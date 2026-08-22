"use client";

import { useCallback, useEffect, useRef, useState } from "react";

type Mode = "parallel" | "serial";
type View = "runtime" | "mask";
type Segment = [number, number];

type Timing = {
  total: number;
  segments: Record<"prefix" | "trigger" | "pathA" | "pathB" | "summary" | "final", Segment>;
};

const COPY = {
  prefix: "делители(196)",
  pathA: "196 = 2² × 7²  →  (2 + 1)(2 + 1) = 9",
  pathB: "1 · 2 · 4 · 7 · 14 · 28 · 49 · 98 · 196  →  9",
  summary: "9 = 9",
  final: "9",
};

const TIMINGS: Record<Mode, Timing> = {
  parallel: {
    total: 11.2,
    segments: {
      prefix: [0, 2], trigger: [2, 2.6], pathA: [2.6, 7.4], pathB: [2.6, 8], summary: [8, 10], final: [10, 11.2],
    },
  },
  serial: {
    total: 16,
    segments: {
      prefix: [0, 2], trigger: [2, 2.6], pathA: [2.6, 7.4], pathB: [7.4, 12.8], summary: [12.8, 14.8], final: [14.8, 16],
    },
  },
};

const MASK_TOKENS = [
  { name: "П0", group: "prefix" }, { name: "П1", group: "prefix" }, { name: "П2", group: "prefix" },
  { name: "А0", group: "path A" }, { name: "А1", group: "path A" }, { name: "А2", group: "path A" },
  { name: "Б0", group: "path B" }, { name: "Б1", group: "path B" }, { name: "Б2", group: "path B" },
  { name: "Σ0", group: "summary" }, { name: "Σ1", group: "summary" }, { name: "О0", group: "continuation" },
];

const GROUP_STARTS = new Set([0, 3, 6, 9, 11]);

function clamp(value: number, min: number, max: number) {
  return Math.min(Math.max(value, min), max);
}

function segmentProgress(segment: Segment, time: number) {
  return clamp((time - segment[0]) / (segment[1] - segment[0]), 0, 1);
}

function segmentState(segment: Segment, time: number) {
  if (time < segment[0]) return "waiting";
  if (time < segment[1]) return "active";
  return "complete";
}

function typed(text: string, progress: number, fallback = "") {
  if (progress <= 0) return fallback;
  return text.slice(0, Math.max(1, Math.floor(text.length * progress)));
}

function allowedAttention(queryIndex: number, keyIndex: number) {
  const query = MASK_TOKENS[queryIndex];
  const key = MASK_TOKENS[keyIndex];
  if (query.group === "prefix") return key.group === "prefix" && keyIndex <= queryIndex;
  if (query.group === "path A") return key.group === "prefix" || (key.group === "path A" && keyIndex <= queryIndex);
  if (query.group === "path B") return key.group === "prefix" || (key.group === "path B" && keyIndex <= queryIndex);
  return keyIndex <= queryIndex;
}

function linkClass(from: Segment, to: Segment, time: number) {
  const transitionEnd = Math.max(to[0] + 0.3, from[1] + 0.3);
  if (time >= from[1] && time < transitionEnd) return "flow-link active-link";
  if (time >= transitionEnd) return "flow-link complete-link";
  return "flow-link";
}

export function ParallelDemo() {
  const [mode, setMode] = useState<Mode>("parallel");
  const [view, setView] = useState<View>("runtime");
  const [speed, setSpeed] = useState(1);
  const [elapsed, setElapsed] = useState(0);
  const [playing, setPlaying] = useState(false);
  const rafRef = useRef<number | null>(null);

  const config = TIMINGS[mode];
  const s = config.segments;

  useEffect(() => {
    if (!playing) return;
    let last = performance.now();
    const frame = (now: number) => {
      const delta = Math.min((now - last) / 1000, 0.1);
      last = now;
      setElapsed((current) => {
        const next = Math.min(current + delta * speed, config.total);
        if (next >= config.total) window.setTimeout(() => setPlaying(false), 0);
        return next;
      });
      rafRef.current = requestAnimationFrame(frame);
    };
    rafRef.current = requestAnimationFrame(frame);
    return () => {
      if (rafRef.current != null) cancelAnimationFrame(rafRef.current);
    };
  }, [playing, speed, config.total]);

  const reset = useCallback(() => {
    setPlaying(false);
    setElapsed(0);
  }, []);

  const togglePlay = useCallback(() => {
    setElapsed((current) => current >= config.total ? 0 : current);
    setPlaying((current) => !current);
  }, [config.total]);

  const switchMode = (nextMode: Mode) => {
    setMode(nextMode);
    setPlaying(false);
    setElapsed(0);
  };

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.target instanceof HTMLInputElement || event.target instanceof HTMLButtonElement) return;
      if (event.code === "Space") {
        event.preventDefault();
        togglePlay();
      } else if (event.key.toLowerCase() === "r") {
        reset();
      } else if (event.key.toLowerCase() === "m") {
        setView((current) => current === "runtime" ? "mask" : "runtime");
      }
    };
    document.addEventListener("keydown", onKeyDown);
    return () => document.removeEventListener("keydown", onKeyDown);
  }, [reset, togglePlay]);

  const progress = {
    prefix: segmentProgress(s.prefix, elapsed),
    trigger: segmentProgress(s.trigger, elapsed),
    pathA: segmentProgress(s.pathA, elapsed),
    pathB: segmentProgress(s.pathB, elapsed),
    summary: segmentProgress(s.summary, elapsed),
    final: segmentProgress(s.final, elapsed),
  };

  const states = {
    prefix: segmentState(s.prefix, elapsed),
    trigger: segmentState(s.trigger, elapsed),
    pathA: segmentState(s.pathA, elapsed),
    pathB: segmentState(s.pathB, elapsed),
    summary: segmentState(s.summary, elapsed),
    final: segmentState(s.final, elapsed),
  };

  return (
    <main className="visualization" data-mode={mode} data-view={view}>
      <div className="visual-meta" aria-hidden="true">
        <span>Parallel—R1</span>
        <span>{mode === "parallel" ? "02 потока" : "01 поток"}</span>
        <time>{elapsed.toFixed(1)} / {config.total.toFixed(1)}</time>
      </div>

      {view === "runtime" ? (
        <section className="flow-canvas" aria-label="Анимация параллельного рассуждения">
          <svg className="flow-lines" viewBox="0 0 1200 720" preserveAspectRatio="none" aria-hidden="true">
            <path className={linkClass(s.prefix, s.trigger, elapsed)} d="M600 123 L600 190" />
            <path className={linkClass(s.trigger, s.pathA, elapsed)} d="M600 224 C600 268 305 250 305 315" />
            <path className={linkClass(s.trigger, s.pathB, elapsed)} d="M600 224 C600 268 895 250 895 315" />
            <path className={linkClass(s.pathA, s.summary, elapsed)} d="M305 415 C305 486 600 456 600 520" />
            <path className={linkClass(s.pathB, s.summary, elapsed)} d="M895 415 C895 486 600 456 600 520" />
            <path className={linkClass(s.summary, s.final, elapsed)} d="M600 570 L600 632" />
          </svg>

          <div className={`main-value ${states.prefix}-node`}>
            <span>вход</span>
            <strong>{typed(COPY.prefix, progress.prefix, "·")}</strong>
          </div>

          <div className={`parallel-token ${states.trigger}-node`}>&lt;Parallel&gt;</div>

          <article className={`path-node path-a ${states.pathA}-node`}>
            <div className="path-id"><b>А</b><span>разложение</span></div>
            <p>{typed(COPY.pathA, progress.pathA, "·")}</p>
            <i style={{ transform: `scaleX(${progress.pathA})` }} />
          </article>

          <article className={`path-node path-b ${states.pathB}-node`}>
            <div className="path-id"><b>Б</b><span>перебор</span></div>
            <p>{typed(COPY.pathB, progress.pathB, "·")}</p>
            <i style={{ transform: `scaleX(${progress.pathB})` }} />
          </article>

          <div className={`summary-value ${states.summary}-node`}>
            <span>&lt;Summary&gt;</span>
            <strong>{typed(COPY.summary, progress.summary, "·")}</strong>
          </div>

          <div className={`answer-value ${states.final}-node`}>
            <span>ответ</span>
            <strong>{typed(COPY.final, progress.final, "·")}</strong>
          </div>
        </section>
      ) : (
        <section className="mask-canvas" aria-label="Структурная маска внимания">
          <div className="mask-layout">
            <div className="mask-board">
              <div className="mask-axis mask-axis-x">П0 П1 П2&nbsp;&nbsp; А0 А1 А2&nbsp;&nbsp; Б0 Б1 Б2&nbsp;&nbsp; Σ0 Σ1 О0</div>
              <div className="mask-axis mask-axis-y">П · А · Б · Σ · О</div>
              <div className="mask-grid" role="grid" aria-label="Матрица разрешённого внимания">
                {MASK_TOKENS.flatMap((query, queryIndex) => MASK_TOKENS.map((key, keyIndex) => {
                  const allowed = allowedAttention(queryIndex, keyIndex);
                  const crossBlocked = (query.group === "path A" && key.group === "path B") || (query.group === "path B" && key.group === "path A");
                  const className = ["mask-cell", allowed ? "allowed-cell" : "", queryIndex === keyIndex ? "self-cell" : "", !allowed && crossBlocked ? "blocked-cell" : "", GROUP_STARTS.has(keyIndex) ? "group-x" : "", GROUP_STARTS.has(queryIndex) ? "group-y" : ""].filter(Boolean).join(" ");
                  const reason = crossBlocked ? "внимание между ветвями заблокировано" : allowed ? "причинное внимание разрешено" : "будущий токен заблокирован";
                  return <button key={`${query.name}-${key.name}`} type="button" role="gridcell" className={className} aria-label={`${query.name} → ${key.name}: ${reason}`} />;
                }))}
              </div>
            </div>
            <aside className="mask-legend" aria-label="Объяснение маски внимания">
              <span>маска внимания</span>
              <p>Строка — текущий токен. Столбец — токен, информацию которого он может прочитать.</p>
              <ul>
                <li><i className="allowed-swatch" />связь разрешена</li>
                <li><i className="self-swatch" />токен видит себя</li>
                <li><i className="blocked-swatch" />ветви А ↔ Б изолированы</li>
                <li><i className="future-swatch" />будущий токен закрыт</li>
              </ul>
              <small>П — префикс · А/Б — ветви · Σ — сводка · О — ответ</small>
            </aside>
          </div>
        </section>
      )}

      <div className="transport">
        <div className="mode-control" role="group" aria-label="Режим исполнения">
          <button className={mode === "parallel" ? "selected" : ""} onClick={() => switchMode("parallel")} aria-pressed={mode === "parallel"} type="button">параллельно</button>
          <button className={mode === "serial" ? "selected" : ""} onClick={() => switchMode("serial")} aria-pressed={mode === "serial"} type="button">последовательно</button>
        </div>
        <button className="reset-button" onClick={reset} type="button" aria-label="Сбросить демонстрацию">↺</button>
        <button className="play-button" onClick={togglePlay} type="button" aria-label={playing ? "Пауза" : "Запустить"}>{playing ? "Ⅱ" : "▶"}</button>
        <div className="view-control" role="group" aria-label="Представление">
          <button className={view === "runtime" ? "selected" : ""} onClick={() => setView("runtime")} aria-pressed={view === "runtime"} type="button">схема</button>
          <button className={view === "mask" ? "selected" : ""} onClick={() => setView("mask")} aria-pressed={view === "mask"} type="button">маска</button>
        </div>
        <button className="speed-button" onClick={() => setSpeed((current) => current === 1 ? 1.8 : 1)} type="button" aria-label="Изменить скорость">{speed}×</button>
      </div>

      <input className="scrubber" type="range" min="0" max="1000" value={Math.round((elapsed / config.total) * 1000)} onChange={(event) => { setPlaying(false); setElapsed((Number(event.target.value) / 1000) * config.total); }} aria-label="Позиция демонстрации" />
    </main>
  );
}
