import fs from 'fs';
import path from 'path';
import { DoctorReview, ReviewStats, DatasetItem } from './types';
import { loadDatasetItems } from './dataset';

function getDataDir(): string {
  const dir = path.resolve(process.cwd(), 'data');
  if (!fs.existsSync(dir)) {
    fs.mkdirSync(dir, { recursive: true });
  }
  return dir;
}

const REVIEWS_FILE = 'doctor_reviews.json';
const REVIEW_SAMPLE_CSV = 'review_sample.csv';

export function getAllReviews(): Record<string, DoctorReview> {
  const dir = getDataDir();
  const filePath = path.join(dir, REVIEWS_FILE);
  if (!fs.existsSync(filePath)) {
    return {};
  }
  try {
    const raw = fs.readFileSync(filePath, 'utf-8');
    return JSON.parse(raw);
  } catch (e) {
    console.error('Error reading reviews file:', e);
    return {};
  }
}

export function saveDoctorReview(review: DoctorReview): { success: boolean; stats: ReviewStats } {
  const dir = getDataDir();
  const filePath = path.join(dir, REVIEWS_FILE);
  const reviews = getAllReviews();

  reviews[review.image_id] = {
    ...review,
    timestamp: new Date().toISOString(),
  };

  fs.writeFileSync(filePath, JSON.stringify(reviews, null, 2), 'utf-8');

  // Also update review_sample.csv
  updateReviewSampleCSV(reviews);

  return {
    success: true,
    stats: calculateReviewStats(reviews),
  };
}

export function updateReviewSampleCSV(reviews: Record<string, DoctorReview>): void {
  const dir = getDataDir();
  const csvPath = path.join(dir, REVIEW_SAMPLE_CSV);
  const items = loadDatasetItems();
  const itemsMap = new Map(items.map((it) => [it.id, it]));

  const headers = [
    'image_id',
    'split',
    'disease',
    'region',
    'verdict',
    'rejection_reasons',
    'clinical_notes',
    'doctor_name',
    'doctor_title',
    'timestamp',
  ];

  const rows = [headers.join(',')];

  for (const [id, r] of Object.entries(reviews)) {
    const it = itemsMap.get(id);
    const split = it ? it.split : 'train';
    const disease = it ? it.disease : '';
    const region = it ? it.region : '';

    const cleanNotes = (r.clinical_notes || '').replace(/"/g, '""');
    const cleanReasons = (r.rejection_reasons || []).join('; ');

    const line = [
      id,
      split,
      disease,
      `"${region}"`,
      r.verdict,
      `"${cleanReasons}"`,
      `"${cleanNotes}"`,
      `"${(r.doctor_name || '').replace(/"/g, '""')}"`,
      `"${(r.doctor_title || '').replace(/"/g, '""')}"`,
      r.timestamp,
    ].join(',');

    rows.push(line);
  }

  fs.writeFileSync(csvPath, rows.join('\n'), 'utf-8');
}

export function calculateReviewStats(reviews?: Record<string, DoctorReview>): ReviewStats {
  const allReviews = reviews || getAllReviews();
  const items = loadDatasetItems();

  let reviewed_count = 0;
  let accepted_count = 0;
  let rejected_count = 0;
  let flagged_count = 0;

  const by_disease = {
    LSD: { total: 0, reviewed: 0, accepted: 0, rejected: 0, flagged: 0 },
    FMD: { total: 0, reviewed: 0, accepted: 0, rejected: 0, flagged: 0 },
    Healthy: { total: 0, reviewed: 0, accepted: 0, rejected: 0, flagged: 0 },
  };

  const by_split = {
    train: { total: 0, reviewed: 0, accepted: 0 },
    val: { total: 0, reviewed: 0, accepted: 0 },
    test: { total: 0, reviewed: 0, accepted: 0 },
    review: { total: 0, reviewed: 0, accepted: 0 },
  };

  const rejection_reasons_tally: Record<string, number> = {};

  items.forEach((item) => {
    const d = item.disease as 'LSD' | 'FMD' | 'Healthy';
    const s = item.split === 'validation' ? 'val' : item.split;

    if (by_disease[d]) by_disease[d].total++;
    if (by_split[s]) by_split[s].total++;

    const rev = allReviews[item.id];
    if (rev) {
      reviewed_count++;
      if (rev.verdict === 'accepted') {
        accepted_count++;
        if (by_disease[d]) by_disease[d].accepted++;
        if (by_split[s]) by_split[s].accepted++;
      } else if (rev.verdict === 'rejected') {
        rejected_count++;
        if (by_disease[d]) by_disease[d].rejected++;
        (rev.rejection_reasons || []).forEach((reason) => {
          rejection_reasons_tally[reason] = (rejection_reasons_tally[reason] || 0) + 1;
        });
      } else if (rev.verdict === 'flagged') {
        flagged_count++;
        if (by_disease[d]) by_disease[d].flagged++;
      }
      if (by_disease[d]) by_disease[d].reviewed++;
      if (by_split[s]) by_split[s].reviewed++;
    }
  });

  const total_images = items.length;
  const unreviewed_count = Math.max(0, total_images - reviewed_count);
  const reviewed_percentage = total_images > 0 ? (reviewed_count / total_images) * 100 : 0;
  const acceptance_rate = reviewed_count > 0 ? (accepted_count / reviewed_count) * 100 : 0;

  return {
    total_images,
    reviewed_count,
    accepted_count,
    rejected_count,
    flagged_count,
    unreviewed_count,
    reviewed_percentage: Number(reviewed_percentage.toFixed(1)),
    acceptance_rate: Number(acceptance_rate.toFixed(1)),
    by_disease,
    by_split,
    rejection_reasons_tally,
  };
}
