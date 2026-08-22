import type { Metadata } from "next";
import { ParallelDemo } from "./parallel-demo";

export const metadata: Metadata = {
  title: "Parallel-R1 — живая схема выполнения",
  description:
    "Интерактивная визуализация ветвления, параллельных путей, объединения и структурной маски внимания в Parallel-R1.",
};

export default function Home() {
  return <ParallelDemo />;
}
