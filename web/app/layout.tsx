import type { Metadata } from "next";
import { Geist, Geist_Mono } from "next/font/google";
import { Toaster } from "@/components/ui/sonner";
import { SiteHeader } from "@/components/site-header";
import "./globals.css";

const geistSans = Geist({
  variable: "--font-geist-sans",
  subsets: ["latin"],
});

const geistMono = Geist_Mono({
  variable: "--font-geist-mono",
  subsets: ["latin"],
});

export const metadata: Metadata = {
  title: "FonBench — Fon ASR Leaderboard",
  description:
    "Le leaderboard ouvert de la reconnaissance vocale (ASR) pour le fongbe. Soumets ton modèle, compare les WER/CER sur des benchmarks publics.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html
      lang="fr"
      className={`${geistSans.variable} ${geistMono.variable} h-full antialiased`}
    >
      <body className="flex min-h-full flex-col">
        <SiteHeader />
        {children}
        <footer className="mt-auto border-t px-4 py-6 text-center text-xs text-muted-foreground">
          FonBench — benchmark ouvert pour l&apos;ASR fongbe · évaluations
          reproductibles · données sur Hugging Face
        </footer>
        <Toaster />
      </body>
    </html>
  );
}
