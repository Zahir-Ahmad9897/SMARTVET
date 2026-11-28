'use client';

import { useState } from 'react';
import { DatasetItem, reviewFlagLabel } from '@/lib/types';

export function ChatGPTChanges({ item }: { item: DatasetItem }) {
  const [changedOnly, setChangedOnly] = useState(true);
  const review = item.chatgpt_review;
  const qas = item.qas ?? [];
  const changedCount = qas.filter((qa) => qa.chatgpt_change).length;
  const visible = changedOnly ? qas.filter((qa) => qa.chatgpt_change) : qas;

  if (!review?.available) {
    return <p className="py-8 text-sm text-[var(--text-secondary)]">The ChatGPT change log is unavailable for this image.</p>;
  }

  return (
    <section className="space-y-4" aria-label="ChatGPT answer comparison">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h2 className="text-sm font-semibold">{changedCount} of {qas.length} answers changed</h2>
        <label className="flex items-center gap-2 text-xs text-[var(--text-secondary)]">
          <input
            type="checkbox"
            checked={changedOnly}
            onChange={(event) => setChangedOnly(event.target.checked)}
            className="accent-[var(--color-secondary)]"
          />
          Changed answers only
        </label>
      </div>
      <p className="text-xs leading-relaxed text-[var(--text-secondary)]">
        Preliminary edits from image screening and automated checks. Detailed clinical review is pending.
      </p>
      {review.flags.length > 0 && (
        <div className="rounded-xl border border-[var(--border-color)] p-3">
          <h3 className="mb-2 text-xs font-semibold">Image review flags</h3>
          <ul className="flex flex-wrap gap-2">
            {review.flags.map((flag) => (
              <li key={flag} className="rounded-md bg-[var(--bg-muted)] px-2 py-1 text-xs text-[var(--text-secondary)]">
                {reviewFlagLabel(flag)}
              </li>
            ))}
          </ul>
        </div>
      )}
      {visible.length === 0 && (
        <p className="rounded-xl bg-[var(--bg-muted)] p-4 text-sm text-[var(--text-secondary)]">
          No answers were changed for this image. Use “All images” or “Changed answers” in the ChatGPT filter to browse other images.
        </p>
      )}
      <div className="space-y-4">
        {visible.map((qa) => {
          const change = qa.chatgpt_change;
          return (
            <article key={qa.index} className="overflow-hidden rounded-xl border border-[var(--border-color)]">
              <div className="space-y-1 border-b border-[var(--border-color)] px-3 py-3">
                <p className="text-[11px] text-[var(--text-muted)]">{qa.type.replaceAll('_', ' ')} · {change ? 'Edited' : 'Unchanged'}</p>
                <h3 className="text-sm font-semibold">{qa.question}</h3>
              </div>
              <div className="grid grid-cols-1 divide-y divide-[var(--border-color)] xl:grid-cols-2 xl:divide-x xl:divide-y-0">
                <div className="p-3">
                  <h4 className="mb-2 text-xs font-semibold text-[var(--text-secondary)]">Original Qwen answer</h4>
                  <p className="whitespace-pre-wrap break-words text-sm leading-relaxed">{change?.old_answer ?? qa.answer}</p>
                </div>
                <div className="bg-[var(--bg-muted)]/50 p-3">
                  <h4 className="mb-2 text-xs font-semibold text-[var(--color-secondary)]">Updated answer</h4>
                  <p className="whitespace-pre-wrap break-words text-sm leading-relaxed">{qa.answer}</p>
                </div>
              </div>
              {change && (
                <div className="space-y-1 border-t border-[var(--border-color)] px-3 py-3 text-xs leading-relaxed text-[var(--text-secondary)]">
                  <p>{change.reason}</p>
                  <p className="text-[var(--text-muted)]">
                    {change.basis.includes('automated')
                      ? 'Automated wording edit · Image-specific confirmation pending'
                      : change.basis.includes('duplicate')
                        ? 'Applied from an identical image reviewed visually'
                        : 'Visual inspection'}
                  </p>
                </div>
              )}
            </article>
          );
        })}
      </div>
    </section>
  );
}
