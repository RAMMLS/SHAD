import type { Metadata } from "next";
import { Experience } from "./experience";

export const metadata: Metadata = {
  title: "Parallel-R1 — визуализация и метрики",
  description:
    "Интерактивная схема Parallel-R1 и дашборд реального уменьшенного эксперимента обучения.",
};

export default function Home() {
  return <Experience />;
}
