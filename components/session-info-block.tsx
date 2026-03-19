import { auth } from "@/lib/auth";
import { headers } from "next/headers";


export async function SessionInfoBlock() {
  const session = await auth.api.getSession({
    headers: await headers(),
  });

  const userLabel =
    session?.user?.email ?? session?.user?.name ?? "No active session";
  const statusLabel = session ? "Authenticated" : "Guest";

  return (
    <div className="rounded-[26px] border border-white/10 bg-black/18 p-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <p className="text-xs font-medium uppercase tracking-[0.22em] text-zinc-400">
            Session snapshot
          </p>
          <h3 className="mt-2 text-lg font-semibold text-white">{userLabel}</h3>
        </div>
        <div className="rounded-full border border-white/10 bg-white/6 px-3 py-1 text-xs font-medium text-zinc-200">
          {statusLabel}
        </div>
      </div>

      <pre className="mt-5 overflow-x-auto rounded-2xl border border-white/8 bg-slate-950/60 p-4 text-sm leading-6 text-zinc-300">
        {JSON.stringify(session ?? null, null, 2)}
      </pre>
    </div>
  );
}
