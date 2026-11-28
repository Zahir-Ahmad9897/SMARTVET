import fs from 'fs';
import path from 'path';
import { DatasetItem, QAPair } from './types';

export function getCacheDir(): string {
  const p1 = path.resolve(process.cwd(), '../cache');
  if (fs.existsSync(p1)) return p1;
  const p2 = path.resolve(process.cwd(), 'cache');
  if (fs.existsSync(p2)) return p2;
  return p1;
}

// In-memory cache
let _itemsCache: DatasetItem[] | null = null;
let _qaCache: Map<string, QAPair[]> | null = null;
let itemsVersion = '';
let qaVersion = '';

function fileVersion(file: string): string {
  if (!fs.existsSync(file)) return 'missing';
  const stat = fs.statSync(file);
  return `${stat.mtimeMs}:${stat.size}`;
}

// Parse simple CSV with quoted values support
export function parseCSV(text: string): Record<string, string>[] {
  const lines = text.split(/\r?\n/);
  if (lines.length === 0) return [];

  // Parse header, strip BOM if present
  let headerLine = lines[0].replace(/^\uFEFF/, '');
  const headers = parseCSVLine(headerLine);

  const results: Record<string, string>[] = [];
  let i = 1;
  while (i < lines.length) {
    let line = lines[i];
    if (!line.trim()) {
      i++;
      continue;
    }

    // Handle multiline quoted fields
    while (countQuotes(line) % 2 !== 0 && i + 1 < lines.length) {
      i++;
      line += '\n' + lines[i];
    }

    const values = parseCSVLine(line);
    const row: Record<string, string> = {};
    for (let h = 0; h < headers.length; h++) {
      row[headers[h]] = values[h] ?? '';
    }
    results.push(row);
    i++;
  }
  return results;
}

function countQuotes(str: string): number {
  let count = 0;
  for (let i = 0; i < str.length; i++) {
    if (str[i] === '"') count++;
  }
  return count;
}

function parseCSVLine(line: string): string[] {
  const result: string[] = [];
  let cur = '';
  let inQuotes = false;
  for (let i = 0; i < line.length; i++) {
    const c = line[i];
    if (c === '"') {
      if (inQuotes && line[i + 1] === '"') {
        cur += '"';
        i++;
      } else {
        inQuotes = !inQuotes;
      }
    } else if (c === ',' && !inQuotes) {
      result.push(cur.trim());
      cur = '';
    } else {
      cur += c;
    }
  }
  result.push(cur.trim());
  return result;
}

export function loadQAData(): Map<string, QAPair[]> {
  const cacheDir = getCacheDir();
  const vqaFile = path.join(cacheDir, 'vqa_all.csv');
  const version = fileVersion(vqaFile);
  if (_qaCache && qaVersion === version) return _qaCache;
  qaVersion = version;
  const map = new Map<string, QAPair[]>();

  if (!fs.existsSync(vqaFile)) {
    _qaCache = map;
    return map;
  }

  const raw = fs.readFileSync(vqaFile, 'utf-8');
  const rows = parseCSV(raw);

  rows.forEach((row, idx) => {
    const imgFile = row['image_file'] || row['\ufeffimage_file'] || '';
    // Extract base id e.g. img00081 from images/train/FMD/img00081.jpg
    const match = imgFile.match(/(img\d+)/i);
    const imgId = match ? match[1] : imgFile;

    const qa: QAPair = {
      index: idx,
      image_file: imgFile,
      original_path: row['original_path'] || '',
      disease: row['disease'] || '',
      region: row['region'] || '',
      split: row['split'] || '',
      type: row['type'] || '',
      kind: row['kind'] || '',
      source: row['source'] || '',
      question: row['question'] || '',
      answer: row['answer'] || '',
      ref_id: row['ref_id'] || '',
      reference: row['reference'] || '',
    };

    if (!map.has(imgId)) {
      map.set(imgId, []);
    }
    map.get(imgId)!.push(qa);
  });

  _qaCache = map;
  return map;
}

export function loadDatasetItems(): DatasetItem[] {
  const cacheDir = getCacheDir();
  const perImageFile = path.join(cacheDir, 'per_image.csv');
  const reviewImageFile = path.join(cacheDir, 'review_images.csv');
  const version = `${fileVersion(perImageFile)}:${fileVersion(reviewImageFile)}`;
  if (_itemsCache && itemsVersion === version) return _itemsCache;
  itemsVersion = version;

  const rows = [reviewImageFile, perImageFile].flatMap((file) =>
    fs.existsSync(file) ? parseCSV(fs.readFileSync(file, 'utf-8')) : []
  );

  const items: DatasetItem[] = rows.map((r) => {
    const rawId = r['id'] || r['\ufeffid'] || '';
    const imgFile = r['image_file'] || '';
    const splitRaw = r['split'] || 'train';
    const split = (splitRaw === 'validation' ? 'val' : splitRaw) as any;
    const disease = (r['disease'] || 'Healthy') as any;

    return {
      id: rawId,
      image_file: imgFile,
      split: split,
      disease: disease,
      region: r['region'] || '',
      image_quality: r['image_quality'] || 'good',
      visible_findings: r['visible_findings'] || '',
      diagnosis: r['diagnosis'] || '',
      vet_assessment: r['vet_assessment'] || '',
      n_qa: parseInt(r['n_qa'] || '0', 10),
      original_path: r['original_path'] || '',
    };
  });

  _itemsCache = items;
  return items;
}
