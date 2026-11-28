export type DiseaseType = 'LSD' | 'FMD' | 'Healthy';

export type SplitType = 'train' | 'val' | 'test' | 'validation' | 'review';

export type ReviewVerdict = 'accepted' | 'rejected' | 'flagged' | 'unreviewed';

export interface ChatGPTChange {
  csv_record: number;
  image_id: string;
  type: string;
  question: string;
  old_answer: string;
  new_answer: string;
  reason: string;
  basis: string;
}

export interface ChatGPTImageReview {
  available: boolean;
  changed_answers: number;
  flags: string[];
  thumbnail_screened: boolean;
}

export const CHATGPT_FILTERS = [
  ['all', 'All images'],
  ['changed', 'Changed answers'],
  ['unchanged', 'Answers unchanged'],
  ['flagged', 'Flagged images'],
  ['hold_for_species_review', 'Species review'],
  ['hold_for_image_suitability_review', 'Image suitability'],
  ['hold_for_embedded_label_review', 'Embedded disease labels'],
  ['hold_exact_duplicate_for_answer_merge', 'Exact duplicates'],
  ['hold_for_reference_review', 'Reference review'],
] as const;

export function reviewFlagLabel(flag: string): string {
  return CHATGPT_FILTERS.find(([value]) => value === flag)?.[1] ?? flag.replaceAll('_', ' ');
}

export interface QAPair {
  index: number;
  image_file: string;
  original_path: string;
  disease: string;
  region: string;
  split: string;
  type: string;
  kind: string;
  source: string;
  question: string;
  answer: string;
  ref_id?: string;
  reference?: string;
  verdict?: 'accepted' | 'rejected';
  doctor_note?: string;
  chatgpt_change?: ChatGPTChange;
}

export interface DatasetItem {
  id: string;
  image_file: string;
  split: SplitType;
  disease: DiseaseType;
  region: string;
  image_quality: string;
  visible_findings: string;
  diagnosis: string;
  vet_assessment: string;
  n_qa: number;
  original_path: string;
  qas?: QAPair[];
  review?: DoctorReview;
  chatgpt_review?: ChatGPTImageReview;
}

export interface DoctorReview {
  image_id: string;
  verdict: 'accepted' | 'rejected' | 'flagged';
  doctor_name: string;
  doctor_title?: string;
  timestamp: string;
  rejection_reasons: string[];
  clinical_notes: string;
  qa_verdicts?: Record<number, { verdict: 'accepted' | 'rejected'; note?: string }>;
}

export interface ReviewStats {
  total_images: number;
  reviewed_count: number;
  accepted_count: number;
  rejected_count: number;
  flagged_count: number;
  unreviewed_count: number;
  reviewed_percentage: number;
  acceptance_rate: number;
  by_disease: {
    LSD: { total: number; reviewed: number; accepted: number; rejected: number; flagged: number };
    FMD: { total: number; reviewed: number; accepted: number; rejected: number; flagged: number };
    Healthy: { total: number; reviewed: number; accepted: number; rejected: number; flagged: number };
  };
  by_split: {
    train: { total: number; reviewed: number; accepted: number };
    val: { total: number; reviewed: number; accepted: number };
    test: { total: number; reviewed: number; accepted: number };
    review: { total: number; reviewed: number; accepted: number };
  };
  rejection_reasons_tally: Record<string, number>;
}
