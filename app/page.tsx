import { Suspense, type ReactNode } from "react";
import Link from "next/link";
import {
  ArrowUpRight,
  KeyRound,
  Orbit,
  ServerCog,
  ShieldCheck,
} from "lucide-react";

import { Button } from "@/components/ui/button";
import { SessionInfoBlock } from "@/components/session-info-block";


export default async function Home() {
  return (
    <main className="app-shell-page">
      <section className="app-shell grid min-h-[calc(100vh-5rem)] gap-6 lg:grid-cols-1 lg:gap-6">
        <div className="flex flex-col justify-between gap-8">
          <div className="space-y-6">
            <div className="inline-flex w-fit items-center gap-2 rounded-full border border-white/10 bg-white/6 px-3 py-1 text-[0.7rem] font-medium uppercase tracking-[0.22em] text-zinc-300">
              <Orbit className="size-3.5 text-sky-300" />
              VPS Deploy Sandbox
            </div>

            <div className="space-y-4">
              <h1 className="max-w-2xl text-4xl font-semibold tracking-tight text-white sm:text-5xl lg:text-6xl">
                VPS Demo
              </h1>
              <p className="max-w-xl text-sm leading-7 text-zinc-300 sm:text-base">
                Better Auth is already mounted at <code>/api/auth/[...all]</code>.
                Use this page as a polished entry point to inspect session state,
                open the login flow, and verify the project is wired correctly.
              </p>
            </div>

            <div className="flex flex-col gap-3 sm:flex-row">
              <Button
                asChild
                size="lg"
                className="h-11 rounded-full bg-white px-5 text-slate-950 hover:bg-white/90"
              >
                <Link href="/login" prefetch={null}>
                  Open login
                  <ArrowUpRight className="size-4" />
                </Link>
              </Button>
              <Button
                asChild
                size="lg"
                variant="outline"
                className="h-11 rounded-full border-white/12 bg-white/6 px-5 text-white hover:bg-white/10"
              >
                <Link href="/posts/2">View sample route</Link>
              </Button>
            </div>
          </div>

          <div className="grid gap-3 sm:grid-cols-3">
            <FeatureCard
              icon={<ShieldCheck className="size-4" />}
              title="Auth mounted"
              description="Handler is ready for provider and session testing."
            />
            <FeatureCard
              icon={<ServerCog className="size-4" />}
              title="Deploy safe"
              description="Built as a compact sandbox for VPS-oriented checks."
            />
            <FeatureCard
              icon={<KeyRound className="size-4" />}
              title="Env aware"
              description="Keep the required secrets visible before shipping."
            />
          </div>
        </div>

        <div className="flex flex-col gap-4 lg:pt-2">
          <div className="rounded-[26px] border border-white/10 bg-black/18 p-5">
            <div className="flex items-start justify-between gap-4">
              <div className="space-y-2">
                <p className="text-xs font-medium uppercase tracking-[0.22em] text-zinc-400">
                  Stack status
                </p>
                <h2 className="text-2xl font-semibold text-white">
                  Project baseline is ready
                </h2>
                <p className="max-w-md text-sm leading-6 text-zinc-300">
                  Use the login page to validate the auth surface and inspect the
                  live session payload from the same shell.
                </p>
              </div>
              <div className="rounded-2xl border border-emerald-400/20 bg-emerald-400/10 px-3 py-2 text-xs font-medium text-emerald-300">
                Live configuration
              </div>
            </div>

            <div className="mt-5 grid gap-3 sm:grid-cols-3">
              <SummaryTile label="Mode" value="Dark glass UI" />
              <SummaryTile label="Auth route" value="/api/auth" />
              <SummaryTile label="Dynamic sample" value="/posts/2" />
            </div>
          </div>

          <Suspense
            fallback={
              <div className="rounded-[26px] border border-white/10 bg-black/18 p-5 text-sm text-zinc-400">
                Loading session snapshot...
              </div>
            }
          >
            <SessionInfoBlock />
          </Suspense>
        </div>
      </section>
    </main>
  );
}

function FeatureCard({
  icon,
  title,
  description,
}: {
  icon: ReactNode;
  title: string;
  description: string;
}) {
  return (
    <div className="rounded-3xl border border-white/10 bg-black/14 p-4">
      <div className="mb-3 flex size-9 items-center justify-center rounded-2xl bg-white/8 text-sky-200">
        {icon}
      </div>
      <h3 className="text-sm font-medium text-white">{title}</h3>
      <p className="mt-2 text-sm leading-6 text-zinc-400">{description}</p>
    </div>
  );
}

function SummaryTile({
  label,
  value,
}: {
  label: string;
  value: string;
}) {
  return (
    <div className="rounded-2xl border border-white/8 bg-white/6 p-4">
      <p className="text-xs uppercase tracking-[0.18em] text-zinc-500">{label}</p>
      <p className="mt-2 text-sm font-medium text-white">{value}</p>
    </div>
  );
}

function EnvPill({ label }: { label: string }) {
  return (
    <span className="rounded-full border border-white/10 bg-white/6 px-3 py-1.5 text-xs font-medium tracking-[0.16em] text-zinc-200">
      {label}
    </span>
  );
}
