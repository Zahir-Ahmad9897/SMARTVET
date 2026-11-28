'use client';

import React, { useState } from 'react';
import {
  FileText,
  ChevronDown,
  ChevronUp,
  BookOpen,
  Sparkles,
} from 'lucide-react';
import { DatasetItem } from '@/lib/types';

interface AssessmentCardProps {
  item: DatasetItem;
}

export const AssessmentCard: React.FC<AssessmentCardProps> = ({ item }) => {
  const [isExpanded, setIsExpanded] = useState(false);

  if (!item.vet_assessment) return null;

  return (
    <div className="rounded-xl border border-[var(--border-color)] bg-[var(--bg-card)] overflow-hidden shadow-sm transition-colors">
      <button
        type="button"
        onClick={() => setIsExpanded(!isExpanded)}
        className="w-full flex items-center justify-between p-3 text-xs font-semibold text-[var(--text-primary)] hover:bg-[var(--bg-muted)] transition-colors text-left"
      >
        <div className="flex items-center gap-2">
          <BookOpen className="h-4 w-4 text-[var(--color-secondary)]" />
          <span>Detailed Veterinary Clinical Reference (Qwen3-VL-8B)</span>
        </div>
        <div className="flex items-center gap-1.5 text-[11px] text-[var(--text-muted)] font-normal">
          <span>{isExpanded ? 'Hide' : 'View Report'}</span>
          {isExpanded ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
        </div>
      </button>

      {isExpanded && (
        <div className="p-3.5 border-t border-[var(--border-color)] bg-[var(--bg-muted)]/50 text-xs text-[var(--text-primary)] whitespace-pre-line leading-relaxed max-h-64 overflow-y-auto animate-in fade-in">
          {item.vet_assessment}
        </div>
      )}
    </div>
  );
};
