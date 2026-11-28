'use client';

import React from 'react';
import { X, Keyboard } from 'lucide-react';

interface ShortcutsModalProps {
  isOpen: boolean;
  onClose: () => void;
}

const SHORTCUTS = [
  { key: 'A', desc: 'Accept current sample (Clinical match / Valid QA)' },
  { key: 'R', desc: 'Reject current sample (Opens rejection reasons)' },
  { key: 'F', desc: 'Flag sample for peer review / discussion' },
  { key: '→ or N', desc: 'Navigate to next sample' },
  { key: '← or P', desc: 'Navigate to previous sample' },
  { key: '+', desc: 'Zoom in image (+30%)' },
  { key: '-', desc: 'Zoom out image (-30%)' },
  { key: '0', desc: 'Reset zoom & image adjustments' },
  { key: 'Esc', desc: 'Close modals / dialogs' },
];

export const ShortcutsModal: React.FC<ShortcutsModalProps> = ({ isOpen, onClose }) => {
  if (!isOpen) return null;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 backdrop-blur-sm p-4 animate-in fade-in">
      <div className="relative w-full max-w-md rounded-2xl border border-[var(--border-color)] bg-[var(--bg-card)] p-5 shadow-2xl space-y-4 transition-colors">
        <div className="flex items-center justify-between border-b border-[var(--border-color)] pb-3">
          <div className="flex items-center gap-2">
            <div className="p-1.5 rounded-lg bg-[var(--color-secondary-subtle)] text-[var(--color-secondary)]">
              <Keyboard className="h-4 w-4" />
            </div>
            <h3 className="text-sm font-bold text-[var(--text-primary)]">Keyboard Navigation & Hotkeys</h3>
          </div>
          <button
            onClick={onClose}
            className="p-1 rounded-lg text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-muted)] transition-colors"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="space-y-1.5">
          {SHORTCUTS.map((sc) => (
            <div
              key={sc.key}
              className="flex items-center justify-between p-2 rounded-lg bg-[var(--bg-app)] border border-[var(--border-color)] text-xs"
            >
              <span className="text-[var(--text-primary)]">{sc.desc}</span>
              <kbd className="font-mono text-[11px] font-bold px-2 py-0.5 rounded bg-[var(--bg-muted)] text-[var(--color-secondary)] border border-[var(--border-color)]">
                {sc.key}
              </kbd>
            </div>
          ))}
        </div>

        <p className="text-[11px] text-[var(--text-muted)] text-center pt-2">
          Designed for high-efficiency, one-by-one clinical verification.
        </p>
      </div>
    </div>
  );
};
