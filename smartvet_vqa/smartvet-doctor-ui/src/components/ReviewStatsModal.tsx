'use client';

import React from 'react';
import {
  X,
  BarChart3,
  Download,
} from 'lucide-react';
import { ReviewStats } from '@/lib/types';

interface ReviewStatsModalProps {
  stats: ReviewStats | null;
  isOpen: boolean;
  onClose: () => void;
}

export const ReviewStatsModal: React.FC<ReviewStatsModalProps> = ({ stats, isOpen, onClose }) => {
  if (!isOpen || !stats) return null;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 backdrop-blur-sm p-4 animate-in fade-in">
      <div className="relative w-full max-w-2xl rounded-2xl border border-[var(--border-color)] bg-[var(--bg-card)] p-6 shadow-2xl space-y-5 transition-colors">
        {/* Modal Header */}
        <div className="flex items-center justify-between border-b border-[var(--border-color)] pb-3">
          <div className="flex items-center gap-2">
            <div className="p-2 rounded-xl bg-[var(--color-secondary-subtle)] text-[var(--color-secondary)]">
              <BarChart3 className="h-5 w-5" />
            </div>
            <div>
              <h2 className="text-base font-bold text-[var(--text-primary)]">
                SmartVet Clinical Review Analytics
              </h2>
              <p className="text-xs text-[var(--text-secondary)]">
                Summary metrics for publication & thesis report (review_sample.csv)
              </p>
            </div>
          </div>
          <button
            onClick={onClose}
            className="p-1 rounded-lg text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-muted)] transition-colors"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        {/* Global Summary Metric Cards */}
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
          <div className="rounded-xl bg-[var(--bg-muted)] border border-[var(--border-color)] p-3 text-center">
            <span className="text-[11px] font-medium text-[var(--text-secondary)] uppercase">
              Total Reviewed
            </span>
            <div className="text-lg font-bold font-mono text-[var(--text-primary)] mt-1">
              {stats.reviewed_count}{' '}
              <span className="text-xs text-[var(--text-muted)]">/ {stats.total_images}</span>
            </div>
            <span className="text-[10px] text-[var(--color-secondary)] font-mono">
              {stats.reviewed_percentage}% completed
            </span>
          </div>

          <div className="rounded-xl bg-[var(--color-accept-bg)] border border-[var(--color-accept-border)] p-3 text-center">
            <span className="text-[11px] font-medium text-[var(--color-accept)] uppercase">
              Accepted
            </span>
            <div className="text-lg font-bold font-mono text-[var(--color-accept)] mt-1">
              {stats.accepted_count}
            </div>
            <span className="text-[10px] text-[var(--text-secondary)] font-mono">
              {stats.acceptance_rate}% rate
            </span>
          </div>

          <div className="rounded-xl bg-[var(--color-reject-bg)] border border-[var(--color-reject-border)] p-3 text-center">
            <span className="text-[11px] font-medium text-[var(--color-reject)] uppercase">
              Rejected
            </span>
            <div className="text-lg font-bold font-mono text-[var(--color-reject)] mt-1">
              {stats.rejected_count}
            </div>
            <span className="text-[10px] text-[var(--text-secondary)] font-mono">
              {stats.reviewed_count
                ? Math.round((stats.rejected_count / stats.reviewed_count) * 100)
                : 0}
              % of reviewed
            </span>
          </div>

          <div className="rounded-xl bg-[var(--color-flag-bg)] border border-[var(--color-flag-border)] p-3 text-center">
            <span className="text-[11px] font-medium text-[var(--color-flag)] uppercase">
              Flagged
            </span>
            <div className="text-lg font-bold font-mono text-[var(--color-flag)] mt-1">
              {stats.flagged_count}
            </div>
            <span className="text-[10px] text-[var(--text-secondary)]">Needs review</span>
          </div>
        </div>

        {/* Breakdown by Disease */}
        <div className="space-y-2">
          <h3 className="text-xs font-bold uppercase tracking-wider text-[var(--text-primary)]">
            Acceptance Rate by Disease
          </h3>
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5">
            {(['LSD', 'FMD', 'Healthy'] as const).map((d) => {
              const data = stats.by_disease[d];
              const pct = data.reviewed > 0 ? Math.round((data.accepted / data.reviewed) * 100) : 0;
              return (
                <div
                  key={d}
                  className="rounded-xl bg-[var(--bg-muted)] border border-[var(--border-color)] p-3 space-y-1"
                >
                  <div className="flex justify-between text-xs">
                    <span className="font-semibold text-[var(--text-primary)]">
                      {d === 'LSD' ? 'Lumpy Skin' : d === 'FMD' ? 'Foot & Mouth' : 'Healthy Controls'}
                    </span>
                    <span className="font-mono text-[var(--color-secondary)] font-bold">{pct}%</span>
                  </div>
                  <div className="h-1.5 w-full bg-[var(--border-color)] rounded-full overflow-hidden">
                    <div className="bg-[var(--color-secondary)] h-full" style={{ width: `${pct}%` }} />
                  </div>
                  <div className="flex justify-between text-[10px] text-[var(--text-muted)] pt-0.5">
                    <span>
                      {data.accepted} ok / {data.reviewed} rev
                    </span>
                    <span>{data.total} total</span>
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        {/* Top Rejection Reasons */}
        {Object.keys(stats.rejection_reasons_tally).length > 0 && (
          <div className="space-y-2">
            <h3 className="text-xs font-bold uppercase tracking-wider text-[var(--text-primary)]">
              Clinical Rejection Tallies
            </h3>
            <div className="max-h-36 overflow-y-auto space-y-1 pr-1">
              {Object.entries(stats.rejection_reasons_tally).map(([reason, count]) => (
                <div
                  key={reason}
                  className="flex justify-between items-center bg-[var(--bg-muted)] border border-[var(--border-color)] rounded-lg px-3 py-1.5 text-xs"
                >
                  <span className="text-[var(--text-primary)] capitalize">
                    {reason.replace(/_/g, ' ')}
                  </span>
                  <span className="font-mono text-[var(--color-reject)] font-semibold">{count}</span>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* Export Footer */}
        <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[var(--border-color)] pt-3">
          <span className="text-[11px] text-[var(--text-muted)] font-mono">
            SmartVet Research (UET Mardan)
          </span>
          <div className="flex items-center gap-2">
            <a
              href="/api/export?format=json"
              download="smartvet_doctor_reviews.json"
              className="px-3 py-1.5 rounded-lg bg-[var(--bg-muted)] hover:bg-[var(--bg-hover)] text-xs text-[var(--text-primary)] font-medium transition-colors"
            >
              Export JSON
            </a>
            <a
              href="/api/export?format=csv"
              download="review_sample.csv"
              className="flex items-center gap-1.5 px-4 py-1.5 rounded-lg bg-[var(--color-secondary)] hover:bg-[var(--color-secondary-hover)] text-xs text-white font-semibold transition-colors shadow-sm"
            >
              <Download className="h-3.5 w-3.5" />
              <span>Download review_sample.csv</span>
            </a>
          </div>
        </div>
      </div>
    </div>
  );
};
