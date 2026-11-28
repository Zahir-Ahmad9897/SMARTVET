'use client';

import React, { useState } from 'react';
import {
  Stethoscope,
  ShieldAlert,
  ArrowRight,
} from 'lucide-react';

interface StartSessionModalProps {
  isOpen: boolean;
  currentName: string;
  currentTitle: string;
  onStartSession: (name: string, title: string) => void;
  onClose?: () => void;
  canDismiss?: boolean;
}

export const StartSessionModal: React.FC<StartSessionModalProps> = ({
  isOpen,
  currentName,
  currentTitle,
  onStartSession,
  onClose,
  canDismiss = false,
}) => {
  const [name, setName] = useState(currentName || '');
  const [title, setTitle] = useState(currentTitle || 'Veterinary Officer / DVM');
  const [error, setError] = useState('');

  if (!isOpen) return null;

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!name.trim()) {
      setError('Doctor / Reviewer name is required to begin clinical session.');
      return;
    }
    setError('');
    onStartSession(name.trim(), title.trim() || 'Veterinary Officer');
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 backdrop-blur-sm p-4 animate-in fade-in">
      <div className="relative w-full max-w-md rounded-2xl border border-[var(--border-color)] bg-[var(--bg-card)] p-6 shadow-2xl space-y-5 transition-colors">
        {/* Header */}
        <div className="text-center space-y-2">
          <div className="mx-auto flex h-14 w-14 items-center justify-center rounded-2xl bg-gradient-to-br from-[var(--color-primary)] to-[var(--color-secondary)] text-white shadow-md">
            <Stethoscope className="h-7 w-7 text-white" />
          </div>
          <div>
            <h2 className="text-lg font-bold text-[var(--text-primary)] tracking-tight">
              Start Doctor Review Session
            </h2>
            <p className="text-xs text-[var(--text-secondary)] mt-0.5">
              SmartVet VQA Clinical Dataset Verification (LSD & FMD)
            </p>
          </div>
        </div>

        {/* Form */}
        <form onSubmit={handleSubmit} className="space-y-4">
          <div className="space-y-1.5">
            <label className="text-xs font-semibold text-[var(--text-primary)] flex items-center gap-1">
              <span>Doctor / Reviewer Name</span>
              <span className="text-[var(--color-reject)]">*</span>
            </label>
            <input
              type="text"
              required
              autoFocus
              placeholder="e.g. Dr. Muhammad Khan, DVM"
              value={name}
              onChange={(e) => {
                setName(e.target.value);
                if (error) setError('');
              }}
              className="w-full text-xs rounded-xl bg-[var(--bg-muted)] border border-[var(--border-color)] px-3.5 py-2.5 text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:outline-none focus:border-[var(--color-secondary)] transition-colors"
            />
            {error && (
              <p className="text-[11px] text-[var(--color-reject)] flex items-center gap-1 pt-0.5 font-medium">
                <ShieldAlert className="h-3 w-3" />
                {error}
              </p>
            )}
          </div>

          <div className="space-y-1.5">
            <label className="text-xs font-semibold text-[var(--text-primary)]">
              Designation / Professional Affiliation
            </label>
            <input
              type="text"
              placeholder="e.g. Veterinary Medical Officer / Research Fellow"
              value={title}
              onChange={(e) => setTitle(e.target.value)}
              className="w-full text-xs rounded-xl bg-[var(--bg-muted)] border border-[var(--border-color)] px-3.5 py-2.5 text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:outline-none focus:border-[var(--color-secondary)] transition-colors"
            />
          </div>

          <div className="rounded-xl bg-[var(--bg-muted)]/70 border border-[var(--border-color)] p-3 text-[11px] text-[var(--text-secondary)] space-y-1">
            <span className="font-semibold text-[var(--text-primary)] block">
              Session Traceability:
            </span>
            <p>
              Your verdicts and clinical remarks will be saved to <code className="font-mono text-[var(--color-secondary)]">review_sample.csv</code> alongside your reviewer credentials for research verification.
            </p>
          </div>

          <div className="flex items-center justify-end gap-2 pt-1">
            {canDismiss && onClose && (
              <button
                type="button"
                onClick={onClose}
                className="px-4 py-2 rounded-xl text-xs font-medium text-[var(--text-secondary)] hover:text-[var(--text-primary)] transition-colors"
              >
                Cancel
              </button>
            )}
            <button
              type="submit"
              className="flex-1 flex items-center justify-center gap-1.5 px-4 py-2.5 rounded-xl bg-[var(--color-secondary)] hover:bg-[var(--color-secondary-hover)] text-white text-xs font-semibold shadow-md transition-colors"
            >
              <span>Start Review Session</span>
              <ArrowRight className="h-4 w-4" />
            </button>
          </div>
        </form>
      </div>
    </div>
  );
};
