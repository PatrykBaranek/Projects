import Link from "next/link";

import { Button } from "@/components/ui/button";
import { Suspense } from "react";
import { setTimeout } from "node:timers/promises";
import { cacheLife } from "next/cache";


interface PageProps {
  params: Promise<{ id: string; }>
}

export async function generateStaticParams() {
  return [
    { id: '2' },
    { id: '2' },
    { id: '1' },
    { id: '3' },
    { id: '4' },
    { id: '6' },
    { id: '5' },
    { id: '7' },
    { id: '8' },
    { id: '9' },
    { id: '22' },
    { id: '23' },
    { id: '24' },
    { id: '26' },
    { id: '27' },
    { id: '28' },
  ];
}


export default async function Page(props: PageProps) {
  'use cache';
  cacheLife('max');

  return (
    <main className="app-shell-page">
      <section className="app-shell flex max-w-2xl flex-col items-center gap-6 text-center">
        <Suspense fallback={<div>Loading...</div>}>
          <ParamsRender params={props.params} />
        </Suspense>
        <Button asChild>
          <Link href="/2" className="w-30">
            To page
          </Link>
        </Button>
      </section>
    </main>
  );
}

async function ParamsRender({ params }: PageProps) {
  await setTimeout(2000);
  const { id } = await params;

  return (
    <h2 className="text-3xl text-center">
      Now you are on a page {id}
    </h2>
  );
}
