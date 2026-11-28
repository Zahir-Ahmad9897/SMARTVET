'use client';

import React, { useState } from 'react';
import {
  HelpCircle,
  BookOpen,
  Check,
  X,
  FileCheck,
  ShieldAlert,
} from 'lucide-react';
import { QAPair } from '@/lib/types';

interface QASectionProps {
  qas: QAPair[];
  qaVerdicts?: Record<number, { verdict: 'accepted' | 'rejected'; note?: string }>;
  onToggleQAVerdict: (index: number, verdict: 'accepted' | 'rejected', note?: string) => void;
}

export const QASection: React.FC<QASectionProps> = ({
  qas,
  qaVerdicts = {},
  onToggleQAVerdict,
}) => {
  const [filterType, setFilterType] = useState<'all' | 'image' | 'knowledge'>('all');

  if (!qas || qas.length === 0) {
    return (
      <div className="rounded-xl border border-[var(--border-color)] bg-[var(--bg-app)] p-6 text-center text-[var(--text-secondary)] text-xs">
        <HelpCircle className="mx-auto h-6 w-6 text-[var(--text-muted)] mb-1" />
        No QA pairs loaded for this image.
      </div>
    );
  }

  const isImageQA = (kind: string, type: string) =>
    kind === 'image' ||
    ['diagnosis', 'visible_signs', 'location', 'morphology', 'severity'].includes(type);

  const filteredQAs = qas.filter((qa) => {
    if (filterType === 'all') return true;
    if (filterType === 'image') return isImageQA(qa.kind, qa.type);
    if (filterType === 'knowledge') return !isImageQA(qa.kind, qa.type);
    return true;
  });

  const checkSafetyViolation = (text: string): boolean => {
    const rx = /\b(\d+\s*(mg|ml|cc|tablet|dose|gram|injection|bolus))\b/i;
    return rx.test(text);
  };

  return (
    <div className="space-y-3">
      {/* QA Header & Filter Tabs */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-color)] pb-2">
        <div className="flex items-center gap-2">
          <FileCheck className="h-4 w-4 text-[var(--color-secondary)]" />
          <h3 className="text-xs font-bold text-[var(--text-primary)] uppercase tracking-wider">
            VQA Verification Checklist ({qas.length} Pairs)
          </h3>
        </div>

        {/* Filter Pills */}
        <div className="flex items-center gap-1 bg-[var(--bg-muted)] p-0.5 rounded-lg border border-[var(--border-color)] text-[11px]">
          <button
            onClick={() => setFilterType('all')}
            className={`px-2.5 py-1 rounded-md transition-colors ${
              filterType === 'all'
                ? 'bg-[var(--color-secondary)] text-white font-semibold shadow-sm'
                : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
            }`}
          >
            All ({qas.length})
          </button>
          <button
            onClick={() => setFilterType('image')}
            className={`px-2.5 py-1 rounded-md transition-colors ${
              filterType === 'image'
                ? 'bg-[var(--color-secondary)] text-white font-semibold shadow-sm'
                : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
            }`}
          >
            Visual Evidence
          </button>
          <button
            onClick={() => setFilterType('knowledge')}
            className={`px-2.5 py-1 rounded-md transition-colors ${
              filterType === 'knowledge'
                ? 'bg-[var(--color-secondary)] text-white font-semibold shadow-sm'
                : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
            }`}
          >
            Clinical Knowledge
          </button>
        </div>
      </div>

      {/* QA Items List */}
      <div className="space-y-2.5 max-h-[460px] overflow-y-auto pr-1">
        {filteredQAs.map((qa, idx) => {
          const currentVerdict = qaVerdicts[qa.index]?.verdict;
          const currentNote = qaVerdicts[qa.index]?.note;
          const isSafetyAlert = checkSafetyViolation(qa.answer);

          return (
            <div
              key={qa.index ?? idx}
              className={`rounded-xl border transition-all p-3 text-xs ${
                currentVerdict === 'rejected'
                  ? 'border-[var(--color-reject)]/50 bg-[var(--color-reject-bg)]'
                  : currentVerdict === 'accepted'
                  ? 'border-[var(--color-accept)]/50 bg-[var(--color-accept-bg)]'
                  : 'border-[var(--border-color)] bg-[var(--bg-card)] hover:border-[var(--color-secondary)]/40'
              }`}
            >
              {/* Question Row with Tags and Quick Actions */}
              <div className="flex items-start justify-between gap-2">
                <div className="space-y-1 flex-1">
                  <div className="flex flex-wrap items-center gap-1.5">
                    <span className="font-mono text-[10px] text-[var(--text-secondary)] bg-[var(--bg-muted)] px-1.5 py-0.5 rounded border border-[var(--border-color)]">
                      Q{qa.index + 1}
                    </span>
                    <span className="font-semibold text-[11px] text-[var(--color-secondary)] bg-[var(--color-secondary-subtle)] px-2 py-0.5 rounded border border-[var(--color-secondary)]/30 uppercase">
                      {qa.type.replace(/_/g, ' ')}
                    </span>
                    {qa.ref_id && (
                      <span className="text-[10px] font-mono text-[var(--text-secondary)] bg-[var(--bg-app)] px-1.5 py-0.5 rounded border border-[var(--border-color)] flex items-center gap-1">
                        <BookOpen className="h-2.5 w-2.5 text-[var(--color-primary)]" />
                        {qa.ref_id}
                      </span>
                    )}
                    {isSafetyAlert && (
                      <span className="text-[10px] text-[var(--color-reject)] bg-[var(--color-reject-bg)] border border-[var(--color-reject-border)] px-1.5 py-0.5 rounded flex items-center gap-1 font-semibold">
                        <ShieldAlert className="h-3 w-3" />
                        Drug Dose Flagged
                      </span>
                    )}
                  </div>
                  <h4 className="font-semibold text-[var(--text-primary)] text-xs pt-0.5">
                    {qa.question}
                  </h4>
                </div>

                {/* Per-QA Accept / Reject Quick Buttons */}
                <div className="flex items-center gap-1 shrink-0">
                  <button
                    onClick={() =>
                      onToggleQAVerdict(
                        qa.index,
                        currentVerdict === 'accepted' ? ('unreviewed' as any) : 'accepted'
                      )
                    }
                    title="Mark this QA pair as Valid"
                    className={`h-7 w-7 rounded-lg flex items-center justify-center border transition-colors ${
                      currentVerdict === 'accepted'
                        ? 'bg-[var(--color-accept)] border-[var(--color-accept)] text-white shadow-sm'
                        : 'bg-[var(--bg-muted)] border border-[var(--border-color)] text-[var(--text-secondary)] hover:text-[var(--color-accept)] hover:border-[var(--color-accept)]/40'
                    }`}
                  >
                    <Check className="h-3.5 w-3.5" />
                  </button>
                  <button
                    onClick={() =>
                      onToggleQAVerdict(
                        qa.index,
                        currentVerdict === 'rejected' ? ('unreviewed' as any) : 'rejected',
                        currentNote
                      )
                    }
                    title="Mark this QA pair as Inaccurate/Reject"
                    className={`h-7 w-7 rounded-lg flex items-center justify-center border transition-colors ${
                      currentVerdict === 'rejected'
                        ? 'bg-[var(--color-reject)] border-[var(--color-reject)] text-white shadow-sm'
                        : 'bg-[var(--bg-muted)] border border-[var(--border-color)] text-[var(--text-secondary)] hover:text-[var(--color-reject)] hover:border-[var(--color-reject)]/40'
                    }`}
                  >
                    <X className="h-3.5 w-3.5" />
                  </button>
                </div>
              </div>

              {/* Answer Content */}
              <div className="mt-2 rounded-lg bg-[var(--bg-muted)] border border-[var(--border-color)] p-2.5 text-[var(--text-primary)] leading-relaxed font-sans text-xs">
                {qa.answer}
              </div>

              {/* Reference Citation if present */}
              {qa.reference && (
                <div className="mt-1.5 text-[11px] text-[var(--text-muted)] italic flex items-start gap-1 pl-1">
                  <span className="text-[var(--color-secondary)] font-medium">Ref:</span>
                  <span>{qa.reference}</span>
                </div>
              )}

              {/* Doctor correction note if rejected */}
              {currentVerdict === 'rejected' && (
                <div className="mt-2 pt-2 border-t border-[var(--color-reject)]/30 flex items-center gap-2">
                  <span className="text-[11px] text-[var(--color-reject)] font-medium shrink-0">Note:</span>
                  <input
                    type="text"
                    value={currentNote || ''}
                    onChange={(e) => onToggleQAVerdict(qa.index, 'rejected', e.target.value)}
                    placeholder="Brief reason for QA rejection (e.g. hallucinated sign, incorrect dose)..."
                    className="w-full text-[11px] bg-[var(--bg-card)] border border-[var(--color-reject)]/40 rounded px-2 py-1 text-[var(--text-primary)] focus:outline-none focus:border-[var(--color-reject)]"
                  />
                </div>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
};
