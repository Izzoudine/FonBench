"use client";

import { useRouter } from "next/navigation";
import { createClient } from "@/lib/supabase/client";
import { Button } from "@/components/ui/button";
import { Avatar, AvatarFallback } from "@/components/ui/avatar";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuGroup,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";

type Props = {
  email: string;
  name: string | null;
  isAdmin: boolean;
};

export function UserMenu({ email, name, isAdmin }: Props) {
  const router = useRouter();

  async function signOut() {
    const supabase = createClient();
    await supabase.auth.signOut();
    router.push("/");
    router.refresh();
  }

  // Initiales : 1re lettre du prénom + 1re lettre du nom
  // (« Izzoudine Kanta » → IK), sinon début de l'email.
  const source = name?.trim() || email;
  const words = source.split(/[\s._-]+/).filter(Boolean);
  const initials = (
    words.length >= 2 ? `${words[0][0]}${words[1][0]}` : source.slice(0, 2)
  ).toUpperCase();

  return (
    <DropdownMenu>
      <DropdownMenuTrigger
        render={
          <Button
            variant="ghost"
            className="gap-1 rounded-full px-1.5 hover:bg-white/10"
          />
        }
      >
        <Avatar className="size-8">
          <AvatarFallback className="bg-amber-600 text-xs font-semibold text-white">
            {initials}
          </AvatarFallback>
        </Avatar>
        <svg
          viewBox="0 0 12 12"
          className="size-3 text-white/70"
          aria-hidden
        >
          <path
            d="M2.5 4.5 6 8l3.5-3.5"
            fill="none"
            stroke="currentColor"
            strokeWidth="1.5"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        </svg>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end" className="w-56">
        <DropdownMenuGroup>
          <DropdownMenuLabel className="truncate">
            {name ?? email}
          </DropdownMenuLabel>
          <DropdownMenuSeparator />
          <DropdownMenuItem onClick={() => router.push("/profile")}>
            Mon profil
          </DropdownMenuItem>
          <DropdownMenuItem onClick={() => router.push("/submissions")}>
            Mes soumissions
          </DropdownMenuItem>
          <DropdownMenuItem onClick={() => router.push("/submit")}>
            Soumettre un modèle
          </DropdownMenuItem>
          {isAdmin && (
            <DropdownMenuItem onClick={() => router.push("/admin")}>
              Administration
            </DropdownMenuItem>
          )}
          <DropdownMenuSeparator />
          <DropdownMenuItem onClick={signOut} variant="destructive">
            Se déconnecter
          </DropdownMenuItem>
        </DropdownMenuGroup>
      </DropdownMenuContent>
    </DropdownMenu>
  );
}
