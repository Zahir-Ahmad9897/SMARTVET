import fs from 'fs';
import path from 'path';
import { getCacheDir } from './dataset';
import { ChatGPTChange, ChatGPTImageReview } from './types';

interface ChangeLog {
  corrections: ChatGPTChange[];
  image_review: {
    image_id: string;
    flags: string[];
    thumbnail_screened: boolean;
  }[];
}

interface ChangeData {
  available: boolean;
  changes: Map<number, ChatGPTChange>;
  images: Map<string, ChatGPTImageReview>;
}

let cached: ChangeData | undefined;
let cachedVersion = '';

export function loadChatGPTChanges(): ChangeData {
  const file = path.resolve(getCacheDir(), '../outputs/smartvet_vqa_validation/vqa_changes.json');
  if (!fs.existsSync(file)) {
    return { available: false, changes: new Map(), images: new Map() };
  }

  const stat = fs.statSync(file);
  const version = `${stat.mtimeMs}:${stat.size}`;
  if (cached && cachedVersion === version) return cached;

  const log: ChangeLog = JSON.parse(fs.readFileSync(file, 'utf8'));
  if (!Array.isArray(log.corrections) || !Array.isArray(log.image_review)) {
    throw new Error('The ChatGPT change log has an unsupported format.');
  }
  const images = new Map<string, ChatGPTImageReview>();
  for (const image of log.image_review) {
    images.set(image.image_id, {
      available: true,
      changed_answers: 0,
      flags: image.flags,
      thumbnail_screened: image.thumbnail_screened,
    });
  }
  const changes = new Map<number, ChatGPTChange>();
  for (const change of log.corrections) {
    // QA indexes are zero-based CSV record positions, excluding the header.
    changes.set(change.csv_record - 2, change);
    const image = images.get(change.image_id);
    if (image) image.changed_answers++;
  }
  cached = { available: true, changes, images };
  cachedVersion = version;
  return cached;
}
