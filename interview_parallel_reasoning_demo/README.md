# Parallel-R1 visualization

Полноэкранная интерактивная схема для показа механики Parallel-R1 на собеседовании. Это детерминированная учебная визуализация: она не вызывает модель и не выдаёт условную шкалу времени за benchmark статьи.

Hosted version: [parallel-r1-visualization.gravitynode2.chatgpt.site](https://parallel-r1-visualization.gravitynode2.chatgpt.site)

## Что показано

- fork после специального токена `<Parallel>`;
- две независимые ветви с одинаковым prefix;
- параллельный и последовательный режимы с одинаковой логической работой;
- join через `<Summary>` и продолжение основного ответа;
- структурная attention mask с заблокированным cross-path attention.

## Управление

- `Space` — запуск или пауза;
- `R` — сброс;
- `M` — flow / attention mask;
- нижняя шкала — ручной scrub по trace.

## Локальный запуск

Требуется Node.js `>=22.13.0`.

```bash
npm install
npm run dev
```

Проверка:

```bash
npm run lint
npm test
```

## Источники механики

- [Parallel-R1: Towards Parallel Thinking via Reinforcement Learning](https://arxiv.org/abs/2509.07980)
- [zhengkid/Parallel-R1](https://github.com/zhengkid/Parallel-R1)

## Русский перевод статьи

- [Полный перевод в Markdown](research/Parallel_R1_2509.07980v2_полный_перевод_RU.md)
- [Свёрстанный PDF](../output/pdf/Parallel_R1_2509.07980v2_полный_перевод_RU.pdf)

PDF воспроизводимо собирается из Markdown и четырёх иллюстраций:

```bash
python3 research/build_parallel_r1_russian_pdf.py
```
