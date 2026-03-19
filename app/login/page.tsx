import Link from "next/link";
import { headers } from "next/headers";

import { Suspense } from "react";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardFooter,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { auth } from "@/lib/auth";
import { SessionInfoBlock } from "@/components/session-info-block";


export default async function LoginPage() {
  return (
    <main className="app-shell-page">
      <section className="app-shell flex max-w-3xl flex-col gap-6">
        <div className="space-y-2">
          <p className="text-xs font-medium uppercase tracking-[0.24em] text-zinc-400">
            Access
          </p>
          <h1 className="text-3xl font-semibold text-white">Login</h1>
          <p className="text-sm text-zinc-300">
            Minimal Better Auth entry page for this project.
          </p>
        </div>

        <Card className="w-full border border-white/10 bg-black/20 backdrop-blur-sm">
          <CardHeader className="space-y-2">
            <CardTitle className="text-2xl">Session</CardTitle>
            <CardDescription className="text-zinc-400">
              Inspect the current auth state and navigate back home.
            </CardDescription>
          </CardHeader>

          <CardContent className="space-y-4">
            <Suspense fallback={<div>Loading session state info...</div>}>
              <SessionStateInfo />
            </Suspense>
            <Suspense fallback={<div>Loading session info block...</div>}>
              <SessionInfoBlock />
            </Suspense>
          </CardContent>

          <CardFooter className="flex gap-3 border-white/10 bg-white/5">
            <Button asChild>
              <Link href="/">Back home</Link>
            </Button>
          </CardFooter>
        </Card>
      </section>
    </main>
  );
}

async function SessionStateInfo() {
  const session = await auth.api.getSession({
    headers: await headers(),
  });

  if (!session) {
    return (
      <div className="rounded-lg border border-white/10 bg-white/5 p-4">
        <p className="text-sm text-zinc-300">
          No login method is enabled yet. Add a social provider or
          database-backed email/password flow to make this page perform
          sign-in.
        </p>
      </div>
    );
  }

  return (
    <div className="rounded-lg border border-emerald-400/20 bg-emerald-400/10 p-4">
      <p className="text-sm font-medium text-emerald-300">
        You already have an active session.
      </p>
    </div>
  );
}
