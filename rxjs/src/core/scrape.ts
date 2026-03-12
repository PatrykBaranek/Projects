
import * as cheerio from 'cheerio';

async function scrapeHTML(url: string) {
  const res = await fetch(url);

  if (!res.ok) {
    throw new Error(`Request failed with status ${res.status}`);
  }

  const html = await res.text();

  const $ = cheerio.load(html);
  console.log('html', $.root().html());
  const title = $('h1').first().text().trim() || null;
  console.log('Title:', title);
}

scrapeHTML('https://www.google.com/');