import { NextRequest, NextResponse } from "next/server";
import puppeteer from "puppeteer";


export async function GET(request: NextRequest) {
  const url = request.nextUrl.searchParams.get("url");

  if (!url) {
    return NextResponse.json(
      { error: 'Missing "url" query parameter.' },
      { status: 400 }
    );
  }

  let parsedUrl: URL;

  try {
    parsedUrl = new URL(url);
  } catch {
    return NextResponse.json(
      { error: 'Invalid "url" query parameter.' },
      { status: 400 }
    );
  }

  const browser = await puppeteer.launch({
    headless: false,
  });

  try {
    const page = await browser.newPage();

    await page.goto(parsedUrl.toString(), {
      waitUntil: "networkidle2",
      timeout: 30_000,
    });

    const title = await page.title();

    return NextResponse.json({
      title,
      url: parsedUrl.toString(),
    });
  } finally {
    await browser.close();
  }
}
