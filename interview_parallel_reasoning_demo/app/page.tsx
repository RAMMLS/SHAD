import type { Metadata } from "next";
import { ParallelDemo } from "./parallel-demo";

export const metadata: Metadata = {
  title: "Parallel-R1 — Live Runtime Lab",
  description:
    "Интерактивная визуализация fork, parallel paths, summary и structured attention mask в Parallel-R1.",
};

export default function Home() {
  return <ParallelDemo />;
}
