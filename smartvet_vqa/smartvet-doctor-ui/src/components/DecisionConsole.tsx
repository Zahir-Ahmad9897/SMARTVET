'use client';

import React, { useState, useEffect } from 'react';
import {
  Check,
  X,
  Flag,
  ChevronLeft,
  ChevronRight,
  AlertOctagon,
  CheckCircle2,
  Plus,
  Stethoscope,
  ChevronDown,
} from 'lucide-react';
import { DoctorReview, DatasetItem } from '@/lib/types';

interface DecisionConsoleProps {
  item: DatasetItem;
  detailItem?: DatasetItem | null;
  currentReview?: DoctorReview;
  onSaveVerdict: (review: DoctorReview) => void;
  onNext: () => void;
  onPrev: () => void;
  doctorName: string;
  doctorTitle: string;
  hasNext: boolean;
  hasPrev: boolean;
  onPromptSession?: () => void;
}

const COMMON_REJECTION_REASONS = [
  { id: 'wrong_diagnosis', label: 'Misdiagnosed Disease' },
  { id: 'hallucinated_lesions', label: 'Hallucinated Signs / Lesions' },
  { id: 'wrong_location', label: 'Wrong Anatomical Site' },
  { id: 'unsafe_advice', label: 'Unsafe Drug / Treatment Advice' },
  { id: 'poor_image_quality', label: 'Poor Image Quality' },
  { id: 'other', label: 'Other Error' },
];

const PRESET_CLINICAL_COMMENTS = [
  'Add a clinical remark (optional)...',
  'Lesions are classic circumscribed nodules consistent with Lumpy Skin Disease (LSD).',
  'Mucosal vesicles on muzzle and tongue consistent with Foot-and-Mouth Disease (FMD).',
  'Healthy cattle control confirmed; no pathological lesions observed.',
  'Misdiagnosed: Lesions resemble insect bites/dermatophilosis rather than LSD.',
  'Misdiagnosed: Oral inflammation resembles bovine viral diarrhoea (BVD) rather than FMD.',
  'Prescription antibiotic dosage mentioned without mandatory veterinary consultation disclaimer.',
];

export const DecisionConsole: React.FC<DecisionConsoleProps> = ({
  item,
  detailItem,
  currentReview,
  onSaveVerdict,
  onNext,
  onPrev,
  doctorName,
  doctorTitle,
  hasNext,
  hasPrev,
  onPromptSession,
}) => {
  const [verdict, setVerdict] = useState<'accepted' | 'rejected' | 'flagged' | null>(
    currentReview?.verdict || null
  );
  const [selectedReasons, setSelectedReasons] = useState<string[]>(
    currentReview?.rejection_reasons || []
  );
  const [customReasonInput, setCustomReasonInput] = useState<string>('');
  const [clinicalNotes, setClinicalNotes] = useState<string>(currentReview?.clinical_notes || '');
  const [savedBanner, setSavedBanner] = useState(false);

  useEffect(() => {
    setVerdict(currentReview?.verdict || null);
    setSelectedReasons(currentReview?.rejection_reasons || []);
    setClinicalNotes(currentReview?.clinical_notes || '');
    setCustomReasonInput('');
    setSavedBanner(false);
  }, [item.id, currentReview]);

  const ensureDoctorSession = (): boolean => {
    if (!doctorName.trim()) {
      if (onPromptSession) onPromptSession();
      return false;
    }
    return true;
  };

  const handleVerdictClick = (v: 'accepted' | 'rejected' | 'flagged') => {
    if (!ensureDoctorSession()) return;

    setVerdict(v);
    const reviewPayload: DoctorReview = {
      image_id: item.id,
      verdict: v,
      doctor_name: doctorName,
      doctor_title: doctorTitle,
      timestamp: new Date().toISOString(),
      rejection_reasons: v === 'rejected' ? (selectedReasons.length > 0 ? selectedReasons : ['wrong_diagnosis']) : [],
      clinical_notes: clinicalNotes,
      qa_verdicts: currentReview?.qa_verdicts,
    };
    onSaveVerdict(reviewPayload);
    setSavedBanner(true);
    setTimeout(() => setSavedBanner(false), 2500);
  };

  const handleReasonToggle = (reasonId: string) => {
    if (!ensureDoctorSession()) return;

    const updated = selectedReasons.includes(reasonId)
      ? selectedReasons.filter((r) => r !== reasonId)
      : [...selectedReasons, reasonId];
    setSelectedReasons(updated);

    if (verdict === 'rejected') {
      onSaveVerdict({
        image_id: item.id,
        verdict: 'rejected',
        doctor_name: doctorName,
        doctor_title: doctorTitle,
        timestamp: new Date().toISOString(),
        rejection_reasons: updated,
        clinical_notes: clinicalNotes,
        qa_verdicts: currentReview?.qa_verdicts,
      });
    }
  };

  const handleAddCustomReason = (e: React.FormEvent) => {
    e.preventDefault();
    if (!customReasonInput.trim()) return;
    const customId = `custom: ${customReasonInput.trim()}`;
    if (!selectedReasons.includes(customId)) {
      const updated = [...selectedReasons, customId];
      setSelectedReasons(updated);
      setCustomReasonInput('');
      if (verdict === 'rejected') {
        onSaveVerdict({
          image_id: item.id,
          verdict: 'rejected',
          doctor_name: doctorName,
          doctor_title: doctorTitle,
          timestamp: new Date().toISOString(),
          rejection_reasons: updated,
          clinical_notes: clinicalNotes,
          qa_verdicts: currentReview?.qa_verdicts,
        });
      }
    }
  };

  const handleNotesChange = (notes: string) => {
    setClinicalNotes(notes);
    if (verdict) {
      onSaveVerdict({
        image_id: item.id,
        verdict: verdict,
        doctor_name: doctorName,
        doctor_title: doctorTitle,
        timestamp: new Date().toISOString(),
        rejection_reasons: selectedReasons,
        clinical_notes: notes,
        qa_verdicts: currentReview?.qa_verdicts,
      });
    }
  };

  const displayDiagnosis = detailItem?.diagnosis || item.diagnosis;
  const displaySigns = detailItem?.visible_findings || item.visible_findings;

  return (
    <div className="flex flex-col h-full justify-between space-y-4">
      {/* Top Clinical Assessment Snapshot */}
      <div className="space-y-3">
        {/* Model Diagnosis Highlight */}
        <div className="rounded-xl bg-[var(--bg-muted)] border border-[var(--border-color)] p-3">
          <div className="flex items-center justify-between text-xs mb-1">
            <span className="font-semibold text-[var(--text-secondary)] flex items-center gap-1.5">
              <Stethoscope className="h-3.5 w-3.5 text-[var(--color-primary)]" />
              <span>Model Diagnosis:</span>
            </span>
            <span className="font-mono text-[11px] text-[var(--text-muted)]">Qwen3-VL-8B</span>
          </div>
          <p className="text-sm font-semibold text-[var(--text-primary)] leading-snug">
            {displayDiagnosis}
          </p>
          {displaySigns && (
            <p className="text-xs text-[var(--text-secondary)] mt-1.5 pt-1.5 border-t border-[var(--border-color)] line-clamp-2">
              <span className="font-medium text-[var(--text-primary)]">Visible Signs: </span>
              {displaySigns}
            </p>
          )}
        </div>

        {/* Saved Toast Status */}
        {savedBanner && (
          <div className="flex items-center justify-center gap-1.5 py-1 px-3 rounded-lg bg-[var(--color-accept-bg)] border border-[var(--color-accept-border)] text-[var(--color-accept)] text-xs font-semibold animate-in fade-in">
            <CheckCircle2 className="h-4 w-4" />
            <span>Verdict Recorded & Saved to Dataset</span>
          </div>
        )}

        {/* 3 Large, Clean Verdict Buttons */}
        <div className="space-y-1.5">
          <label className="text-[11px] font-bold uppercase tracking-wider text-[var(--text-secondary)]">
            Doctor Verdict:
          </label>
          <div className="grid grid-cols-3 gap-2.5">
            {/* Accept Button */}
            <button
              type="button"
              onClick={() => handleVerdictClick('accepted')}
              className={`flex flex-col items-center justify-center py-3.5 px-2 rounded-xl border font-bold text-xs transition-all cursor-pointer ${
                verdict === 'accepted'
                  ? 'bg-[var(--color-accept)] border-[var(--color-accept)] text-white shadow-md ring-2 ring-[var(--color-accept)]/30'
                  : 'bg-[var(--color-accept-bg)] border-[var(--color-accept-border)] text-[var(--color-accept)] hover:brightness-95'
              }`}
            >
              <div className="flex items-center gap-1.5 mb-1">
                <Check className="h-4 w-4" />
                <span className="text-sm">Accept</span>
              </div>
              <span className="text-[10px] font-mono opacity-75">[A]</span>
            </button>

            {/* Reject Button */}
            <button
              type="button"
              onClick={() => handleVerdictClick('rejected')}
              className={`flex flex-col items-center justify-center py-3.5 px-2 rounded-xl border font-bold text-xs transition-all cursor-pointer ${
                verdict === 'rejected'
                  ? 'bg-[var(--color-reject)] border-[var(--color-reject)] text-white shadow-md ring-2 ring-[var(--color-reject)]/30'
                  : 'bg-[var(--color-reject-bg)] border-[var(--color-reject-border)] text-[var(--color-reject)] hover:brightness-95'
              }`}
            >
              <div className="flex items-center gap-1.5 mb-1">
                <X className="h-4 w-4" />
                <span className="text-sm">Reject</span>
              </div>
              <span className="text-[10px] font-mono opacity-75">[R]</span>
            </button>

            {/* Flag Button */}
            <button
              type="button"
              onClick={() => handleVerdictClick('flagged')}
              className={`flex flex-col items-center justify-center py-3.5 px-2 rounded-xl border font-bold text-xs transition-all cursor-pointer ${
                verdict === 'flagged'
                  ? 'bg-[var(--color-flag)] border-[var(--color-flag)] text-white shadow-md ring-2 ring-[var(--color-flag)]/30'
                  : 'bg-[var(--color-flag-bg)] border-[var(--color-flag-border)] text-[var(--color-flag)] hover:brightness-95'
              }`}
            >
              <div className="flex items-center gap-1.5 mb-1">
                <Flag className="h-4 w-4" />
                <span className="text-sm">Flag</span>
              </div>
              <span className="text-[10px] font-mono opacity-75">[F]</span>
            </button>
          </div>
        </div>

        {/* Progressive Disclosure: Only Show Rejection Reasons when Rejected */}
        {verdict === 'rejected' && (
          <div className="space-y-2.5 rounded-xl bg-[var(--color-reject-bg)] border border-[var(--color-reject-border)] p-3 animate-in fade-in zoom-in-95">
            <div className="flex items-center gap-1.5 text-xs font-bold text-[var(--color-reject)] uppercase tracking-wider">
              <AlertOctagon className="h-3.5 w-3.5" />
              <span>Select Rejection Reasons:</span>
            </div>

            <div className="grid grid-cols-2 sm:grid-cols-3 gap-1.5">
              {COMMON_REJECTION_REASONS.map((r) => {
                const isSelected = selectedReasons.includes(r.id);
                return (
                  <button
                    key={r.id}
                    type="button"
                    onClick={() => handleReasonToggle(r.id)}
                    className={`flex items-center gap-1.5 p-2 rounded-lg text-left text-xs transition-all border ${
                      isSelected
                        ? 'bg-[var(--color-reject)] border-[var(--color-reject)] text-white font-semibold'
                        : 'bg-[var(--bg-card)] border-[var(--border-color)] text-[var(--text-primary)] hover:border-[var(--color-reject)]/40'
                    }`}
                  >
                    <div
                      className={`h-3 w-3 rounded flex items-center justify-center border text-[8px] flex-shrink-0 ${
                        isSelected
                          ? 'bg-white text-[var(--color-reject)] border-white'
                          : 'border-[var(--border-color)] bg-[var(--bg-muted)]'
                      }`}
                    >
                      {isSelected && <Check className="h-2 w-2" />}
                    </div>
                    <span className="text-[11px] leading-tight">{r.label}</span>
                  </button>
                );
              })}
            </div>

            {/* Custom Rejection Reason Input */}
            <form onSubmit={handleAddCustomReason} className="flex items-center gap-1.5 pt-1">
              <input
                type="text"
                placeholder="Custom reason (e.g. tick bites, poor lighting)..."
                value={customReasonInput}
                onChange={(e) => setCustomReasonInput(e.target.value)}
                className="flex-1 text-xs rounded-lg bg-[var(--bg-card)] border border-[var(--border-color)] px-2.5 py-1.5 text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:outline-none focus:border-[var(--color-reject)]"
              />
              <button
                type="submit"
                className="px-3 py-1.5 rounded-lg bg-[var(--color-reject)] text-white text-xs font-semibold flex items-center gap-1 shadow-sm hover:brightness-110 transition-colors"
              >
                <Plus className="h-3.5 w-3.5" />
                <span>Add</span>
              </button>
            </form>

            {/* Display custom reasons tags */}
            {selectedReasons.filter((r) => r.startsWith('custom:')).length > 0 && (
              <div className="flex flex-wrap gap-1 pt-1">
                {selectedReasons
                  .filter((r) => r.startsWith('custom:'))
                  .map((r) => (
                    <span
                      key={r}
                      onClick={() => handleReasonToggle(r)}
                      className="inline-flex items-center gap-1 text-[10px] font-medium px-2 py-0.5 rounded-full bg-[var(--color-reject)] text-white cursor-pointer hover:brightness-110"
                      title="Click to remove"
                    >
                      <span>{r.replace('custom: ', '')}</span>
                      <X className="h-2.5 w-2.5" />
                    </span>
                  ))}
              </div>
            )}
          </div>
        )}

        {/* Optional Clinical Remarks Field */}
        <div className="space-y-1.5">
          <div className="flex items-center justify-between text-xs text-[var(--text-secondary)]">
            <span className="font-medium text-[11px]">Doctor Remarks / Note (Optional):</span>
            {clinicalNotes && (
              <button
                type="button"
                onClick={() => handleNotesChange('')}
                className="text-[10px] text-[var(--text-muted)] hover:text-[var(--color-reject)] transition-colors"
              >
                Clear
              </button>
            )}
          </div>

          <div className="relative">
            <select
              onChange={(e) => {
                if (e.target.value && !e.target.value.startsWith('Add')) {
                  const updated = clinicalNotes ? `${clinicalNotes}; ${e.target.value}` : e.target.value;
                  handleNotesChange(updated);
                }
                e.target.value = '';
              }}
              className="w-full text-xs rounded-lg bg-[var(--bg-muted)] border border-[var(--border-color)] px-2.5 py-1 text-[var(--text-primary)] focus:outline-none mb-1.5 cursor-pointer"
            >
              {PRESET_CLINICAL_COMMENTS.map((s, idx) => (
                <option key={idx} value={s} disabled={idx === 0}>
                  {s}
                </option>
              ))}
            </select>
          </div>

          <textarea
            rows={2}
            value={clinicalNotes}
            onChange={(e) => handleNotesChange(e.target.value)}
            placeholder="Type optional clinical findings, field observations, or farmer recommendations..."
            className="w-full text-xs rounded-xl bg-[var(--bg-muted)] border border-[var(--border-color)] p-2.5 text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:outline-none focus:border-[var(--color-secondary)] resize-none leading-relaxed transition-colors"
          />
        </div>
      </div>

      {/* Prominent Next / Previous Action Bar */}
      <div className="pt-3 border-t border-[var(--border-color)] flex items-center justify-between gap-3">
        <button
          type="button"
          onClick={onPrev}
          disabled={!hasPrev}
          className="flex items-center gap-1 px-3 py-2 rounded-xl bg-[var(--bg-muted)] hover:bg-[var(--bg-hover)] border border-[var(--border-color)] text-xs font-semibold text-[var(--text-primary)] disabled:opacity-30 disabled:pointer-events-none transition-colors cursor-pointer"
        >
          <ChevronLeft className="h-4 w-4" />
          <span>Previous [←]</span>
        </button>

        <span className="text-[11px] font-mono text-[var(--text-muted)]">
          {verdict ? (
            <span className="text-[var(--color-secondary)] font-semibold">✓ Review Recorded</span>
          ) : (
            'Awaiting verdict'
          )}
        </span>

        <button
          type="button"
          onClick={onNext}
          disabled={!hasNext}
          className="flex items-center gap-1.5 px-5 py-2 rounded-xl bg-[var(--color-secondary)] hover:bg-[var(--color-secondary-hover)] text-white text-xs font-bold shadow-md disabled:opacity-30 disabled:pointer-events-none transition-all cursor-pointer"
        >
          <span>Next Image</span>
          <ChevronRight className="h-4 w-4" />
          <span className="text-[10px] font-mono opacity-80">[→]</span>
        </button>
      </div>
    </div>
  );
};
