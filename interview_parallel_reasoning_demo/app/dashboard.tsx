"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  LabelList,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { readBenchmarkWorkbook } from "./xlsx-loader";

type Row = Record<string, string | number | boolean | null>;
type DashboardData = {
  experiment: {
    id: string;
    claim: string;
    model: string;
    hardware: string;
    train_samples: number;
    test_samples: number;
  };
  training_history: Row[];
  evaluation_history: Row[];
  paper_benchmarks: {
    parallel_r1: { rows: Row[] };
    apr: { equal_budget: Row[]; before_after_rl: Row[] };
  };
};

type MetricKey =
  | "train_loss"
  | "validation_loss"
  | "exact_match"
  | "valid_parallel_structure_rate"
  | "average_latency_seconds"
  | "average_generation_tokens_per_second";

const COLORS = { base: "#e7e4dc", article: "#b9b8b0", sequential_sft: "#f0795e", parallel_sft: "#7888ff" };
const TRAINED_VARIANTS = new Set(["sequential_sft", "parallel_sft"]);
const VARIANT_LABELS = { base: "Исходная модель", sequential_sft: "Наше последовательное SFT", parallel_sft: "Наше параллельное SFT" };
const METRICS: Record<MetricKey, { label: string; axisLabel: string; source: "train" | "eval"; digits: number; percent?: boolean; unit?: string }> = {
  train_loss: { label: "ошибка обучения", axisLabel: "ошибка, без единиц", source: "train", digits: 2 },
  validation_loss: { label: "ошибка проверки", axisLabel: "ошибка, без единиц", source: "train", digits: 2 },
  exact_match: { label: "точность", axisLabel: "точность, %", source: "eval", digits: 0, percent: true },
  valid_parallel_structure_rate: { label: "структура ответа", axisLabel: "ответы по шаблону, %", source: "eval", digits: 0, percent: true },
  average_latency_seconds: { label: "задержка", axisLabel: "задержка, с", source: "eval", digits: 2, unit: " с" },
  average_generation_tokens_per_second: { label: "скорость", axisLabel: "скорость, токенов/с", source: "eval", digits: 1, unit: " ток/с" },
};

function number(value: unknown) {
  return typeof value === "number" ? value : Number(value ?? 0);
}

function formatted(value: unknown, metric: MetricKey) {
  const config = METRICS[metric];
  const numeric = number(value) * (config.percent ? 100 : 1);
  return `${numeric.toFixed(config.digits)}${config.percent ? "%" : config.unit ?? ""}`;
}

function metricAxisWidth(metric: MetricKey) {
  if (metric === "average_generation_tokens_per_second") return 104;
  if (metric === "average_latency_seconds") return 82;
  return 72;
}

function wideHistory(rows: Row[], metric: MetricKey) {
  const byStep = new Map<number, Record<string, number>>();
  for (const row of rows) {
    const variant = String(row.variant ?? "");
    if (!TRAINED_VARIANTS.has(variant) || row[metric] === null || row[metric] === undefined) continue;
    const step = number(row.step);
    const point = byStep.get(step) ?? { step };
    point[variant] = number(row[metric]);
    byStep.set(step, point);
  }

  return [...byStep.values()].sort((left, right) => left.step - right.step);
}

function baselineMetric(rows: Row[], metric: MetricKey) {
  const base = rows.find((row) => row.variant === "base");
  if (!base || base[metric] === null || base[metric] === undefined) return null;
  return number(base[metric]);
}

function finalRows(rows: Row[]) {
  const variants = ["base", "sequential_sft", "parallel_sft"];
  return variants.map((variant) => rows.filter((row) => row.variant === variant).sort((a, b) => number(b.step) - number(a.step))[0]).filter(Boolean);
}

function bestRow(rows: Row[], variant: string) {
  return rows
    .filter((row) => row.variant === variant)
    .sort((left, right) => number(right.exact_match) - number(left.exact_match) || number(left.step) - number(right.step))[0];
}

function deltaLabel(value: number, baseline: number) {
  const delta = value - baseline;
  if (Math.abs(delta) < 0.05) return "—";
  return `${delta > 0 ? "+" : ""}${delta.toFixed(1)} п.п.`;
}

function MetricTooltip({ active, payload, label, metric }: { active?: boolean; payload?: Array<{ dataKey: string; value: number; color: string }>; label?: number; metric: MetricKey }) {
  if (!active || !payload?.length) return null;
  return (
    <div className="chart-tooltip">
      <span>шаг {label}</span>
      {payload.map((item) => <b key={item.dataKey} style={{ color: item.color }}>{VARIANT_LABELS[item.dataKey as keyof typeof VARIANT_LABELS]} · {formatted(item.value, metric)}</b>)}
    </div>
  );
}

export function Dashboard() {
  const [data, setData] = useState<DashboardData | null>(null);
  const [metric, setMetric] = useState<MetricKey>("exact_match");
  const [sourceLabel, setSourceLabel] = useState("встроенный прогон");
  const [uploadState, setUploadState] = useState("");
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    fetch("/data/dashboard_data.json").then((response) => {
      if (!response.ok) throw new Error("Не удалось загрузить данные");
      return response.json();
    }).then(setData).catch((error) => setUploadState(error instanceof Error ? error.message : "Ошибка данных"));
  }, []);

  const sourceRows = useMemo(() => !data ? [] : METRICS[metric].source === "train" ? data.training_history : data.evaluation_history, [data, metric]);
  const history = useMemo(() => wideHistory(sourceRows, metric), [sourceRows, metric]);
  const baselineValue = useMemo(() => baselineMetric(sourceRows, metric), [sourceRows, metric]);
  const hasBaseline = baselineValue !== null;
  const finals = useMemo(() => finalRows(data?.evaluation_history ?? []), [data]);
  const aprBudget = data?.paper_benchmarks.apr.equal_budget ?? [];
  const localComparison = useMemo(() => {
    const rows = data?.evaluation_history ?? [];
    const base = bestRow(rows, "base");
    const sequential = bestRow(rows, "sequential_sft");
    const parallel = bestRow(rows, "parallel_sft");
    const parallelFinal = rows.filter((row) => row.variant === "parallel_sft").sort((left, right) => number(right.step) - number(left.step))[0];
    return [
      base && { label: "Наша база", row: base },
      sequential && { label: `Последовательное SFT · лучший шаг ${sequential.step}`, row: sequential },
      parallel && { label: `Параллельное SFT · лучший шаг ${parallel.step}`, row: parallel },
      parallelFinal && parallelFinal !== parallel && { label: `Параллельное SFT · финальный шаг ${parallelFinal.step}`, row: parallelFinal },
    ].filter(Boolean) as Array<{ label: string; row: Row }>;
  }, [data]);
  const articleLocalChart = useMemo(() => {
    const localRows = data?.evaluation_history ?? [];
    const paperRows = data?.paper_benchmarks.parallel_r1.rows ?? [];
    const localBase = bestRow(localRows, "base");
    const localSequential = bestRow(localRows, "sequential_sft");
    const localParallel = bestRow(localRows, "parallel_sft");
    const paperBase = paperRows.find((row) => row.method === "Qwen3-4B-Base");
    const paperSequential = paperRows.find((row) => row.method === "GRPO (DAPO)");
    const paperParallel = paperRows.find((row) => row.method === "Parallel-R1-Seen");
    if (!localBase || !localSequential || !localParallel || !paperBase || !paperSequential || !paperParallel) return [];
    return [
      { approach: "база", article: number(paperBase.average_percent), local: number(localBase.exact_match) * 100 },
      { approach: "последовательно", article: number(paperSequential.average_percent), local: number(localSequential.exact_match) * 100 },
      { approach: "параллельно", article: number(paperParallel.average_percent), local: number(localParallel.exact_match) * 100 },
    ];
  }, [data]);

  async function upload(file: File | undefined) {
    if (!file || !data) return;
    try {
      const imported = await readBenchmarkWorkbook(file);
      setData({ ...data, training_history: imported.training_history as Row[], evaluation_history: imported.evaluation_history as Row[] });
      setSourceLabel(file.name);
      setUploadState("книга загружена");
    } catch (error) {
      setUploadState(error instanceof Error ? error.message : "Не удалось прочитать книгу");
    }
  }

  if (!data) return <main className="dashboard dashboard-loading"><span>{uploadState || "загрузка метрик"}</span></main>;

  return (
    <main className="dashboard">
      <header className="dashboard-head">
        <div className="dashboard-head-copy">
          <span className="eyebrow">наши данные · маленькая модель · реальное локальное обучение</span>
          <h1>Наш мини-эксперимент</h1>
          <p>Qwen2.5-0.5B · Apple M3 · 16 задач GSM8K</p>
        </div>
        <div className="data-actions">
          <a href="/data/parallel_r1_benchmarks.xlsx" download>скачать Excel</a>
          <button type="button" onClick={() => inputRef.current?.click()}>загрузить Excel</button>
          <input ref={inputRef} type="file" accept=".xlsx" onChange={(event) => upload(event.target.files?.[0])} />
        </div>
      </header>

      <section className="dyno-panel">
        <div className="panel-meta">
          <span>наши локальные метрики · {sourceLabel}</span>
          <span>{data.experiment.hardware}</span>
        </div>
        <div className="metric-switcher" role="group" aria-label="Метрика истории обучения">
          {(Object.keys(METRICS) as MetricKey[]).map((key) => (
            <button type="button" key={key} className={metric === key ? "selected" : ""} aria-pressed={metric === key} onClick={() => setMetric(key)}>{METRICS[key].label}</button>
          ))}
        </div>
        {metric === "valid_parallel_structure_rate" && (
          <p className="metric-note">
            Доля ответов, где модель закрыла <code>&lt;Parallel&gt;</code>, записала минимум две ветви <code>&lt;Path&gt;</code> и после них добавила <code>&lt;Summary&gt;</code>. Правильность решения эта метрика не проверяет.
          </p>
        )}
        <p className="metric-origin">
          {hasBaseline
            ? "Две цветные линии — модели, которые мы обучали сами. Штриховая черта — один контрольный замер исходной модели до обучения, а не третья история обучения."
            : "Две цветные линии — модели, которые мы обучали сами. Контрольной черты нет: исходная модель не обучалась, поэтому для неё train loss и validation loss не измерялись."}
        </p>
        <div className="history-chart" aria-label={`График: ${METRICS[metric].label}`}>
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={history} margin={{ top: 16, right: 20, bottom: 14, left: 12 }}>
              <CartesianGrid stroke="#555650" strokeDasharray="2 7" vertical={false} />
              <XAxis
                dataKey="step"
                height={42}
                stroke="#9c9c94"
                tickLine={false}
                axisLine={false}
                tick={{ fontSize: 10 }}
                label={{ value: "шаг обучения, №", position: "insideBottom", offset: -5, fill: "#9c9c94", fontSize: 9 }}
              />
              <YAxis
                width={metricAxisWidth(metric)}
                stroke="#9c9c94"
                tickLine={false}
                axisLine={false}
                tick={{ fontSize: 10 }}
                tickMargin={8}
                tickFormatter={(value) => formatted(value, metric)}
                label={{ value: METRICS[metric].axisLabel, angle: -90, position: "insideLeft", offset: 0, fill: "#9c9c94", fontSize: 9 }}
              />
              <Tooltip content={<MetricTooltip metric={metric} />} cursor={{ stroke: "#e7e4dc", strokeDasharray: "3 5" }} />
              {baselineValue !== null && (
                <ReferenceLine
                  y={baselineValue}
                  stroke={COLORS.base}
                  strokeWidth={1.5}
                  strokeDasharray="7 6"
                  ifOverflow="extendDomain"
                  label={{ value: `исходная модель до обучения · ${formatted(baselineValue, metric)}`, position: "insideTopRight", fill: COLORS.base, fontSize: 9 }}
                />
              )}
              <Line type="monotone" dataKey="sequential_sft" stroke={COLORS.sequential_sft} strokeWidth={2} dot={{ r: 2, fill: COLORS.sequential_sft }} connectNulls />
              <Line type="monotone" dataKey="parallel_sft" stroke={COLORS.parallel_sft} strokeWidth={2} dot={{ r: 2, fill: COLORS.parallel_sft }} connectNulls />
            </LineChart>
          </ResponsiveContainer>
        </div>
        <div className="chart-legend">
          {hasBaseline && <span className="base">контроль до обучения · один замер</span>}
          <span className="coral">обучили сами · последовательно</span>
          <span className="blue">обучили сами · параллельно</span>
          <i>{uploadState}</i>
        </div>
      </section>

      <section className="local-grid" aria-label="Итоговые локальные метрики">
        {finals.map((row) => (
          <article className="run-card" key={String(row.variant)}>
            <div><span>{VARIANT_LABELS[String(row.variant) as keyof typeof VARIANT_LABELS]}</span><b>{row.variant === "base" ? "до обучения" : `шаг ${row.step}`}</b></div>
            <strong>{formatted(row.exact_match, "exact_match")}</strong>
            <dl>
              <div><dt>структура соблюдена</dt><dd>{formatted(row.valid_parallel_structure_rate, "valid_parallel_structure_rate")}</dd></div>
              <div><dt>задержка</dt><dd>{formatted(row.average_latency_seconds, "average_latency_seconds")}</dd></div>
              <div><dt>скорость</dt><dd>{formatted(row.average_generation_tokens_per_second, "average_generation_tokens_per_second")}</dd></div>
            </dl>
          </article>
        ))}
      </section>

      <section className="source-break" aria-label="Переход к результатам статей">
        <span>дальше — сравнение с публикациями</span>
        <strong>Результаты статей — не наши модели и не наше обучение</strong>
      </section>

      <section className="paper-section">
        <div className="section-title"><span>Статья №1 · Parallel-R1</span><b>опубликованные данные ↔ наш мини-эксперимент</b></div>
        <div className="source-pair" aria-label="Источники данных сравнительного графика">
          <div className="source-article"><span>серые столбцы · данные авторов</span><strong>Статья Parallel-R1</strong><small>Qwen3-4B · среднее по четырём математическим наборам</small></div>
          <div className="source-local"><span>синие столбцы · обучили мы</span><strong>Наш мини-эксперимент</strong><small>Qwen2.5-0.5B · точное совпадение на 16 задачах GSM8K</small></div>
        </div>
        <div className="article-local-chart" aria-label="График точности статьи Parallel-R1 и нашего локального запуска">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={articleLocalChart} margin={{ top: 30, right: 18, bottom: 14, left: 8 }}>
              <CartesianGrid stroke="#555650" strokeDasharray="2 7" vertical={false} />
              <XAxis
                dataKey="approach"
                height={42}
                stroke="#9c9c94"
                axisLine={false}
                tickLine={false}
                tick={{ fontSize: 9 }}
                label={{ value: "подход", position: "insideBottom", offset: -5, fill: "#9c9c94", fontSize: 9 }}
              />
              <YAxis
                domain={[0, 100]}
                width={72}
                stroke="#9c9c94"
                axisLine={false}
                tickLine={false}
                tickFormatter={(value) => `${value}%`}
                tick={{ fontSize: 9 }}
                label={{ value: "точность, %", angle: -90, position: "insideLeft", offset: 0, fill: "#9c9c94", fontSize: 9 }}
              />
              <Tooltip formatter={(value) => `${Number(value).toFixed(1)}%`} contentStyle={{ background: "#292a27", border: "1px solid #555650", fontSize: 10 }} />
              <Legend wrapperStyle={{ fontSize: 10 }} />
              <Bar name="Статья Parallel-R1" dataKey="article" fill={COLORS.article} radius={0}>
                <LabelList dataKey="article" position="top" formatter={(value: unknown) => `${number(value).toFixed(1)}%`} fill="#e7e4dc" fontSize={9} />
              </Bar>
              <Bar name="Наш локальный прогон" dataKey="local" fill={COLORS.parallel_sft} radius={0}>
                <LabelList dataKey="local" position="top" formatter={(value: unknown) => `${number(value).toFixed(1)}%`} fill="#e7e4dc" fontSize={9} />
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
        <p className="comparison-note">Одинаковая шкала нужна для сопоставления результатов, но это не прямой рейтинг: модели и задания разные. Сравниваем каждый последовательный и параллельный подход прежде всего с его собственной исходной моделью.</p>
        <div className="paper-table">
          <div className="paper-row paper-row-head"><span>метод</span><span>точность</span><span>к своей базе</span><span>ответы по шаблону</span></div>
          <div className="paper-group"><span>Статья · Qwen3-4B · среднее по AIME25, AIME24, AMC23 и MATH</span></div>
          {data.paper_benchmarks.parallel_r1.rows.map((row) => (
            <div className="paper-row" key={String(row.method)}>
              <span>{row.method}</span>
              <span>{number(row.average_percent).toFixed(1)}%</span>
              <span>{deltaLabel(number(row.average_percent), number(data.paper_benchmarks.parallel_r1.rows[0]?.average_percent))}</span>
              <span>{number(row.parallel_ratio_percent).toFixed(1)}%</span>
            </div>
          ))}
          <div className="paper-group paper-group-local"><span>Наш запуск · Qwen2.5-0.5B · точное совпадение на 16 задачах GSM8K</span></div>
          {localComparison.map(({ label, row }) => (
            <div className="paper-row paper-row-local" key={`${row.variant}-${row.step}`}>
              <span>{label}</span>
              <span>{formatted(row.exact_match, "exact_match")}</span>
              <span>{deltaLabel(number(row.exact_match) * 100, number(localComparison[0]?.row.exact_match) * 100)}</span>
              <span>{formatted(row.valid_parallel_structure_rate, "valid_parallel_structure_rate")}</span>
            </div>
          ))}
        </div>
        <p className="comparison-note">Проценты показаны рядом для обзора, но это не прямой рейтинг моделей: в статье другая модель и четыре сложных набора, у нас — 16 задач GSM8K. Честнее сравнивать изменение каждого метода относительно своей базы.</p>
      </section>

      <section className="apr-grid">
        <div className="section-title"><span>Статья №2 · APR · только данные авторов</span><b>не наш прогон · Countdown · 228M</b></div>
        <div className="apr-chart" aria-label="Точность APR при равном бюджете">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={aprBudget} layout="vertical" margin={{ top: 8, right: 18, bottom: 14, left: 34 }}>
              <CartesianGrid stroke="#555650" strokeDasharray="2 7" horizontal={false} />
              <XAxis
                type="number"
                domain={[0, 100]}
                height={42}
                stroke="#9c9c94"
                axisLine={false}
                tickLine={false}
                tickFormatter={(value) => `${value}%`}
                tick={{ fontSize: 9 }}
                label={{ value: "точность, %", position: "insideBottom", offset: -5, fill: "#9c9c94", fontSize: 9 }}
              />
              <YAxis
                type="category"
                dataKey="constraint"
                width={124}
                stroke="#9c9c94"
                axisLine={false}
                tickLine={false}
                tick={{ fontSize: 9 }}
                label={{ value: "условие бюджета", angle: -90, position: "insideLeft", offset: -28, fill: "#9c9c94", fontSize: 9 }}
              />
              <Tooltip formatter={(value) => `${Number(value).toFixed(1)}%`} contentStyle={{ background: "#292a27", border: "1px solid #555650", fontSize: 10 }} />
              <Legend wrapperStyle={{ fontSize: 10 }} />
              <Bar name="SoS+" dataKey="baseline_accuracy_percent" fill={COLORS.sequential_sft} radius={0} />
              <Bar name="APR" dataKey="apr_accuracy_percent" fill={COLORS.parallel_sft} radius={0} />
            </BarChart>
          </ResponsiveContainer>
        </div>
        <div className="apr-evolution">
          {data.paper_benchmarks.apr.before_after_rl.map((row) => (
            <article key={String(row.stage)}>
              <span>{row.stage}</span>
              <strong>{number(row.accuracy_percent).toFixed(1)}%</strong>
              <div><i style={{ width: `${number(row.accuracy_percent)}%` }} /></div>
              <small>{row.average_sequence_tokens} токенов · {row.average_child_threads} дочерних потоков</small>
            </article>
          ))}
        </div>
      </section>

      <section className="terms-legend" aria-label="Расшифровка сокращений">
        <span>обозначения</span>
        <dl>
          <div className="term-apr"><dt>APR</dt><dd>адаптивное параллельное рассуждение с дочерними потоками</dd></div>
          <div className="term-sos"><dt>SoS+</dt><dd>последовательный контроль: те же рассуждения в одной цепочке</dd></div>
          <div><dt>SFT</dt><dd>обучение на готовых правильных примерах</dd></div>
        </dl>
      </section>

      <footer className="dashboard-foot"><span>{data.experiment.model}</span><span>{data.experiment.train_samples} обучающих · {data.experiment.test_samples} тестовых</span><span>локальные данные ≠ результаты статьи</span></footer>
    </main>
  );
}
