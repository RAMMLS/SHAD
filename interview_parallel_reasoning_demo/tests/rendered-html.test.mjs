import assert from "node:assert/strict";
import { access, readFile } from "node:fs/promises";
import test from "node:test";

async function render() {
  const workerUrl = new URL("../dist/server/index.js", import.meta.url);
  workerUrl.searchParams.set("test", `${process.pid}-${Date.now()}`);
  const { default: worker } = await import(workerUrl.href);

  return worker.fetch(
    new Request("http://localhost/", { headers: { accept: "text/html" } }),
    { ASSETS: { fetch: async () => new Response("Not found", { status: 404 }) } },
    { waitUntil() {}, passThroughOnException() {} },
  );
}

test("server-renders the Parallel-R1 visualization", async () => {
  const response = await render();
  assert.equal(response.status, 200);
  assert.match(response.headers.get("content-type") ?? "", /^text\/html\b/i);

  const html = await response.text();
  assert.match(html, /<title>Parallel-R1 — визуализация и метрики<\/title>/i);
  assert.match(html, /Parallel—R1/);
  assert.match(html, /Анимация параллельного рассуждения/);
  assert.match(html, /параллельно/);
  assert.match(html, /последовательно/);
  assert.match(html, /схема/);
  assert.match(html, /маска/);
  assert.match(html, /визуализация/);
  assert.match(html, /сценарий/);
  assert.match(html, /метрики/);
  assert.doesNotMatch(html, />parallel<|>serial<|>flow<|>mask<|>input<|>answer<|workers?/i);
  assert.doesNotMatch(html, /Building your site|Your site is taking shape|react-loading-skeleton/i);
});

test("keeps the implementation deterministic and starter-free", async () => {
  const [component, scenario, dashboard, styles, packageJson] = await Promise.all([
    readFile(new URL("../app/parallel-demo.tsx", import.meta.url), "utf8"),
    readFile(new URL("../app/decision-scenario.tsx", import.meta.url), "utf8"),
    readFile(new URL("../app/dashboard.tsx", import.meta.url), "utf8"),
    readFile(new URL("../app/globals.css", import.meta.url), "utf8"),
    readFile(new URL("../package.json", import.meta.url), "utf8"),
  ]);

  assert.match(component, /const TIMINGS/);
  assert.match(component, /requestAnimationFrame/);
  assert.match(component, /allowedAttention/);
  assert.match(component, /type Mode = "parallel" \| "serial"/);
  assert.match(scenario, /два будущих/);
  assert.match(scenario, /метро \+ экспресс/);
  assert.match(scenario, /requestAnimationFrame/);
  assert.match(scenario, /как успеть на рейс/);
  assert.match(scenario, /оба маршрута проверяются одновременно/);
  assert.match(dashboard, /структура ответа/);
  assert.match(dashboard, /Правильность решения эта метрика не проверяет/);
  assert.match(dashboard, /сопоставления результатов/);
  assert.match(dashboard, /это не прямой рейтинг моделей/);
  assert.match(dashboard, /Наш мини-эксперимент/);
  assert.match(dashboard, /ReferenceLine/);
  assert.match(dashboard, /контроль до обучения · один замер/);
  assert.match(dashboard, /Результаты статей — не наши модели и не наше обучение/);
  assert.match(dashboard, /серые столбцы · данные авторов/);
  assert.match(dashboard, /синие столбцы · обучили мы/);
  assert.match(dashboard, /исходная модель не обучалась/);
  assert.match(dashboard, /useState<MetricKey>\("exact_match"\)/);
  assert.match(dashboard, /Статья Parallel-R1/);
  assert.match(dashboard, /Наш локальный прогон/);
  assert.match(dashboard, /articleLocalChart/);
  assert.doesNotMatch(dashboard, /валидный формат/i);
  assert.match(styles, /--ground: #292a27/);
  assert.doesNotMatch(styles, /radial-gradient|box-shadow:\s*0 0|text-shadow/i);
  assert.doesNotMatch(packageJson, /react-loading-skeleton|site-creator-vinext-starter/);

  await assert.rejects(access(new URL("../app/_sites-preview/SkeletonPreview.tsx", import.meta.url)));
  await assert.rejects(access(new URL("../app/_sites-preview/preview.css", import.meta.url)));
});
