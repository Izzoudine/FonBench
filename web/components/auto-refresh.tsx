"use client";

import { useEffect } from "react";
import { useRouter } from "next/navigation";

// Rafraîchit la page tant qu'une soumission est en cours,
// pour voir les statuts évoluer sans recharger à la main.
export function AutoRefresh({ intervalMs = 10000 }: { intervalMs?: number }) {
  const router = useRouter();

  useEffect(() => {
    const id = setInterval(() => router.refresh(), intervalMs);
    return () => clearInterval(id);
  }, [router, intervalMs]);

  return null;
}
