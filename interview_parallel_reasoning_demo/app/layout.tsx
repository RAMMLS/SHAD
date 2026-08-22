import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  metadataBase: new URL("https://parallel-r1-visualization.gravitynode2.chatgpt.site"),
  title: "Parallel-R1 — живая схема выполнения",
  description:
    "Детерминированная интерактивная демонстрация параллельного ризонинга для собеседования в ШАД.",
  icons: {
    icon: "/favicon.svg",
    shortcut: "/favicon.svg",
  },
  openGraph: {
    title: "Parallel-R1 — живая схема выполнения",
    description: "Одна мысль. Две ветви. Один ответ.",
    type: "website",
    url: "https://parallel-r1-visualization.gravitynode2.chatgpt.site",
    images: [
      {
        url: "/og.png",
        width: 1200,
        height: 630,
        alt: "Parallel-R1: две параллельные ветви сходятся в ответ 9",
      },
    ],
  },
  twitter: {
    card: "summary_large_image",
    title: "Parallel-R1 — живая схема выполнения",
    description: "Одна мысль. Две ветви. Один ответ.",
    images: ["/og.png"],
  },
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="ru">
      <body>{children}</body>
    </html>
  );
}
