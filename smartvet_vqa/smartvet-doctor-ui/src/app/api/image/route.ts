import { NextRequest, NextResponse } from 'next/server';
import fs from 'fs';
import path from 'path';
import { execFile } from 'child_process';
import { promisify } from 'util';

const execFileAsync = promisify(execFile);

function getCacheDir(): string {
  const p1 = path.resolve(process.cwd(), '../cache');
  if (fs.existsSync(p1)) return p1;
  const p2 = path.resolve(process.cwd(), 'cache');
  if (fs.existsSync(p2)) return p2;
  return p1;
}

export async function GET(req: NextRequest) {
  try {
    const { searchParams } = new URL(req.url);
    const id = searchParams.get('id');

    if (!id) {
      return NextResponse.json({ error: 'Missing image id' }, { status: 400 });
    }

    const cleanId = id.replace(/[^a-zA-Z0-9_-]/g, '');
    const cacheDir = getCacheDir();
    const imgPath = path.join(cacheDir, 'images', `${cleanId}.jpg`);

    // Check if already extracted
    if (fs.existsSync(imgPath) && fs.statSync(imgPath).size > 500) {
      const buffer = fs.readFileSync(imgPath);
      return new NextResponse(buffer, {
        status: 200,
        headers: {
          'Content-Type': 'image/jpeg',
          'Cache-Control': 'public, max-age=86400, stale-while-revalidate=604800',
        },
      });
    }

    // Try extracting via python script
    const scriptPath = path.resolve(process.cwd(), '../extract_image.py');
    const fallbackScript = path.resolve(process.cwd(), 'extract_image.py');
    const runnerScript = fs.existsSync(scriptPath) ? scriptPath : fallbackScript;

    if (fs.existsSync(runnerScript)) {
      try {
        await execFileAsync('python', [runnerScript, cleanId], {
          timeout: 10000,
          cwd: path.dirname(runnerScript),
        });

        if (fs.existsSync(imgPath)) {
          const buffer = fs.readFileSync(imgPath);
          return new NextResponse(buffer, {
            status: 200,
            headers: {
              'Content-Type': 'image/jpeg',
              'Cache-Control': 'public, max-age=86400',
            },
          });
        }
      } catch (err: any) {
        console.warn(`Extraction error for ${cleanId}:`, err.message);
      }
    }

    // Fallback placeholder SVG
    const svg = `
      <svg width="600" height="400" viewBox="0 0 600 400" xmlns="http://www.w3.org/2000/svg">
        <rect width="600" height="400" fill="#1e293b"/>
        <text x="300" y="180" font-family="sans-serif" font-size="22" font-weight="bold" fill="#10b981" text-anchor="middle">
          SmartVet Clinical Photo
        </text>
        <text x="300" y="215" font-family="sans-serif" font-size="16" fill="#94a3b8" text-anchor="middle">
          ID: ${cleanId}
        </text>
        <text x="300" y="245" font-family="sans-serif" font-size="13" fill="#64748b" text-anchor="middle">
          Extracting from HF Parquet dataset...
        </text>
      </svg>
    `.trim();

    return new NextResponse(svg, {
      status: 200,
      headers: {
        'Content-Type': 'image/svg+xml',
        'Cache-Control': 'no-cache',
      },
    });
  } catch (err: any) {
    return NextResponse.json({ error: err.message }, { status: 500 });
  }
}
