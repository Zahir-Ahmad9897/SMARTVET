'use client';

import React from 'react';
import {
  Stethoscope,
  Download,
  BarChart3,
  Keyboard,
  UserCheck,
  RefreshCw,
  Sun,
  Moon,
  LogIn,
  Filter,
  ChevronLeft,
  ChevronRight,
  Search,
  X,
} from 'lucide-react';
import { CHATGPT_FILTERS, ReviewStats } from '@/lib/types';

interface HeaderProps {
  stats: ReviewStats | null;
  doctorName: string;
  doctorTitle: string;
  theme: 'light' | 'dark';
  onToggleTheme: () => void;
  onOpenSessionModal: () => void;
  onOpenStats: () => void;
  onOpenShortcuts: () => void;
  onRefresh: () => void;
  isRefreshing?: boolean;
  // Navigation props in header
  currentIndex: number;
  totalItems: number;
  currentDisease?: string;
  onNext: () => void;
  onPrev: () => void;
  hasNext: boolean;
  hasPrev: boolean;
  // Collapsible Filters
  showFilters: boolean;
  onToggleFilters: () => void;
  splitFilter: string;
  setSplitFilter: (v: string) => void;
  diseaseFilter: string;
  setDiseaseFilter: (v: string) => void;
  statusFilter: string;
  setStatusFilter: (v: string) => void;
  changeFilter: string;
  setChangeFilter: (v: string) => void;
  searchQuery: string;
  setSearchQuery: (v: string) => void;
  jumpId: string;
  setJumpId: (v: string) => void;
  onJump: (e: React.FormEvent) => void;
  onResetFilters: () => void;
}

export const Header: React.FC<HeaderProps> = ({
  stats,
  doctorName,
  doctorTitle,
  theme,
  onToggleTheme,
  onOpenSessionModal,
  onOpenStats,
  onOpenShortcuts,
  onRefresh,
  isRefreshing,
  currentIndex,
  totalItems,
  currentDisease,
  onNext,
  onPrev,
  hasNext,
  hasPrev,
  showFilters,
  onToggleFilters,
  splitFilter,
  setSplitFilter,
  diseaseFilter,
  setDiseaseFilter,
  statusFilter,
  setStatusFilter,
  changeFilter,
  setChangeFilter,
  searchQuery,
  setSearchQuery,
  jumpId,
  setJumpId,
  onJump,
  onResetFilters,
}) => {
  const reviewedPct = stats ? stats.reviewed_percentage : 0;
  const isFilterActive =
    splitFilter !== 'all' ||
    diseaseFilter !== 'all' ||
    statusFilter !== 'all' ||
    changeFilter !== 'all' ||
    searchQuery.trim().length > 0;

  const diseaseStyles = {
    LSD: 'bg-[var(--color-primary-subtle)] text-[var(--color-primary)] border-[var(--color-primary)]/40',
    FMD: 'bg-[var(--color-flag-bg)] text-[var(--color-flag)] border-[var(--color-flag-border)]',
    Healthy: 'bg-[var(--color-accept-bg)] text-[var(--color-accept)] border-[var(--color-accept-border)]',
  }[currentDisease || ''] || 'bg-[var(--bg-muted)] text-[var(--text-secondary)] border-[var(--border-color)]';

  return (
    <header className="border-b border-[var(--border-color)] bg-[var(--bg-card)]/95 backdrop-blur-md sticky top-0 z-40 transition-colors">
      {/* Primary Slim Bar */}
      <div className="flex items-center justify-between gap-3 px-4 lg:px-6 py-2 max-w-[1750px] mx-auto">
        {/* Left: Brand & Doctor Profile */}
        <div className="flex items-center gap-3">
          <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-[var(--color-primary)] to-[var(--color-secondary)] text-white shadow-sm flex-shrink-0">
            <Stethoscope className="h-4 w-4 text-white" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <span className="font-bold text-[var(--text-primary)] tracking-tight text-base">
                SmartVet
              </span>
              {doctorName ? (
                <button
                  onClick={onOpenSessionModal}
                  title="Click to edit doctor profile"
                  className="flex items-center gap-1.5 px-2 py-0.5 rounded-md bg-[var(--bg-muted)] hover:bg-[var(--bg-hover)] border border-[var(--border-color)] text-xs text-[var(--text-primary)] font-medium transition-colors"
                >
                  <UserCheck className="h-3 w-3 text-[var(--color-secondary)]" />
                  <span>Dr. {doctorName.replace(/^Dr\.?\s*/i, '')}</span>
                </button>
              ) : (
                <button
                  onClick={onOpenSessionModal}
                  className="flex items-center gap-1 px-2 py-0.5 rounded-md bg-[var(--color-primary)] text-white text-xs font-semibold shadow-sm animate-pulse"
                >
                  <LogIn className="h-3 w-3" />
                  <span>Sign In</span>
                </button>
              )}
            </div>
          </div>
        </div>

        {/* Center: Clean Sample Navigation Hub */}
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={onPrev}
            disabled={!hasPrev}
            title="Previous Sample (← or P)"
            className="flex items-center justify-center h-8 w-8 rounded-lg bg-[var(--bg-muted)] border border-[var(--border-color)] text-[var(--text-primary)] hover:bg-[var(--bg-hover)] disabled:opacity-30 disabled:pointer-events-none transition-colors cursor-pointer"
          >
            <ChevronLeft className="h-4 w-4" />
          </button>

          <div className="flex items-center gap-2 bg-[var(--bg-muted)]/80 border border-[var(--border-color)] rounded-xl px-3 py-1 text-xs shadow-sm font-medium">
            <span className="font-mono text-[var(--text-secondary)]">Sample</span>
            <span className="font-bold font-mono text-[var(--color-secondary)]">
              {totalItems > 0 ? currentIndex + 1 : 0}
            </span>
            <span className="text-[var(--text-muted)]">/</span>
            <span className="font-mono text-[var(--text-primary)]">{totalItems}</span>

            {currentDisease && (
              <span className={`text-[10px] font-bold px-2 py-0.5 rounded-full border ${diseaseStyles}`}>
                {currentDisease}
              </span>
            )}
          </div>

          <button
            type="button"
            onClick={onNext}
            disabled={!hasNext}
            title="Next Sample (→ or N)"
            className="flex items-center gap-1 px-3 py-1 rounded-lg bg-[var(--color-secondary)] hover:bg-[var(--color-secondary-hover)] text-white text-xs font-semibold shadow-sm disabled:opacity-30 disabled:pointer-events-none transition-all cursor-pointer"
          >
            <span className="hidden sm:inline">Next</span>
            <ChevronRight className="h-4 w-4" />
          </button>
        </div>

        {/* Right: Quick Stats, Filter Toggle, CSV & Tools */}
        <div className="flex items-center gap-2 text-xs">
          {/* Quick Review Progress Badge */}
          {stats && (
            <div
              onClick={onOpenStats}
              title={`Reviewed: ${stats.reviewed_count} / ${stats.total_images} (${reviewedPct}%) - Click for full analytics`}
              className="hidden md:flex items-center gap-2 px-2.5 py-1 rounded-lg bg-[var(--bg-muted)] border border-[var(--border-color)] hover:border-[var(--color-secondary)]/40 cursor-pointer transition-colors"
            >
              <span className="text-[11px] text-[var(--text-secondary)]">Progress:</span>
              <span className="font-bold font-mono text-[var(--color-secondary)]">
                {reviewedPct}%
              </span>
              <span className="text-[11px] text-[var(--color-accept)] font-mono font-medium">
                ({stats.accepted_count}✓)
              </span>
            </div>
          )}

          {/* Filter Toggle Button */}
          <button
            onClick={onToggleFilters}
            title="Toggle Filter & Search Drawer"
            className={`flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg border text-xs font-medium transition-colors ${
              showFilters || isFilterActive
                ? 'bg-[var(--color-secondary-subtle)] border-[var(--color-secondary)] text-[var(--color-secondary)] font-semibold'
                : 'bg-[var(--bg-card)] border-[var(--border-color)] text-[var(--text-primary)] hover:bg-[var(--bg-muted)]'
            }`}
          >
            <Filter className="h-3.5 w-3.5" />
            <span className="hidden sm:inline">Filters</span>
            {isFilterActive && (
              <span className="h-1.5 w-1.5 rounded-full bg-[var(--color-secondary)] animate-ping" />
            )}
          </button>

          {/* Shortcuts Button */}
          <button
            onClick={onOpenShortcuts}
            title="Keyboard Shortcuts Cheat Sheet"
            className="p-1.5 rounded-lg bg-[var(--bg-card)] border border-[var(--border-color)] text-[var(--text-muted)] hover:text-[var(--text-primary)] transition-colors"
          >
            <Keyboard className="h-3.5 w-3.5" />
          </button>

          {/* Refresh Button */}
          <button
            onClick={onRefresh}
            title="Refresh Dataset"
            className="p-1.5 rounded-lg bg-[var(--bg-card)] border border-[var(--border-color)] text-[var(--text-muted)] hover:text-[var(--text-primary)] transition-colors"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${isRefreshing ? 'animate-spin text-[var(--color-secondary)]' : ''}`} />
          </button>

          {/* Export CSV Button */}
          <a
            href="/api/export?format=csv"
            download="review_sample.csv"
            title="Export review_sample.csv for Publication / Notebook"
            className="flex items-center gap-1 px-3 py-1.5 text-xs font-semibold rounded-lg bg-[var(--bg-muted)] hover:bg-[var(--bg-hover)] border border-[var(--border-color)] text-[var(--text-primary)] transition-colors"
          >
            <Download className="h-3.5 w-3.5 text-[var(--color-secondary)]" />
            <span className="hidden md:inline">Export CSV</span>
          </a>

          {/* Theme Toggle */}
          <button
            onClick={onToggleTheme}
            title={theme === 'light' ? 'Switch to Dark Mode' : 'Switch to Light Mode'}
            className="p-1.5 rounded-lg bg-[var(--bg-card)] border border-[var(--border-color)] text-[var(--text-primary)] hover:bg-[var(--bg-muted)] transition-colors"
          >
            {theme === 'light' ? (
              <Moon className="h-3.5 w-3.5 text-[var(--color-primary)]" />
            ) : (
              <Sun className="h-3.5 w-3.5 text-[var(--color-secondary)]" />
            )}
          </button>
        </div>
      </div>

      {/* Progressive Disclosure: Collapsible Filter Drawer */}
      {showFilters && (
        <div className="border-t border-[var(--border-color)] bg-[var(--bg-muted)]/95 px-4 lg:px-6 py-2.5 animate-in slide-in-from-top-2 duration-150">
          <div className="flex flex-wrap items-center justify-between gap-3 max-w-[1750px] mx-auto text-xs">
            <div className="flex flex-wrap items-center gap-2">
              {/* Split */}
              <div className="flex items-center gap-1.5 bg-[var(--bg-card)] border border-[var(--border-color)] rounded-lg px-2.5 py-1">
                <span className="text-[11px] text-[var(--text-secondary)] font-medium">Split:</span>
                <select
                  value={splitFilter}
                  onChange={(e) => setSplitFilter(e.target.value)}
                  className="bg-transparent text-[var(--text-primary)] focus:outline-none cursor-pointer text-xs"
                >
                  <option value="all">All Splits</option>
                  <option value="train">Train (1,859)</option>
                  <option value="val">Validation (234)</option>
                  <option value="test">Test (224)</option>
                  <option value="review">Review only</option>
                </select>
              </div>

              {/* Disease */}
              <div className="flex items-center gap-1.5 bg-[var(--bg-card)] border border-[var(--border-color)] rounded-lg px-2.5 py-1">
                <span className="text-[11px] text-[var(--text-secondary)] font-medium">Disease:</span>
                <select
                  value={diseaseFilter}
                  onChange={(e) => setDiseaseFilter(e.target.value)}
                  className="bg-transparent text-[var(--text-primary)] focus:outline-none cursor-pointer text-xs"
                >
                  <option value="all">All Diseases</option>
                  <option value="LSD">LSD (800)</option>
                  <option value="FMD">FMD (745)</option>
                  <option value="Healthy">{stats ? `Healthy (${stats.by_disease.Healthy.total})` : 'Healthy'}</option>
                </select>
              </div>

              {/* Review Status */}
              <div className="flex items-center gap-1.5 bg-[var(--bg-card)] border border-[var(--border-color)] rounded-lg px-2.5 py-1">
                <span className="text-[11px] text-[var(--text-secondary)] font-medium">Status:</span>
                <select
                  value={statusFilter}
                  onChange={(e) => setStatusFilter(e.target.value)}
                  className="bg-transparent text-[var(--text-primary)] focus:outline-none cursor-pointer text-xs"
                >
                  <option value="all">All Status</option>
                  <option value="unreviewed">Unreviewed Only</option>
                  <option value="accepted">Accepted</option>
                  <option value="rejected">Rejected</option>
                  <option value="flagged">Flagged</option>
                </select>
              </div>

              <label className="flex items-center gap-1.5 bg-[var(--bg-card)] border border-[var(--border-color)] rounded-lg px-2.5 py-1">
                <span className="text-[11px] text-[var(--text-secondary)] font-medium">ChatGPT</span>
                <select
                  aria-label="Filter ChatGPT changes"
                  value={changeFilter}
                  onChange={(e) => setChangeFilter(e.target.value)}
                  className="max-w-48 bg-transparent text-[var(--text-primary)] focus:outline-none cursor-pointer text-xs"
                >
                  {CHATGPT_FILTERS.map(([value, label]) => <option key={value} value={value}>{label}</option>)}
                </select>
              </label>

              {/* Keyword Search */}
              <div className="relative flex items-center">
                <Search className="absolute left-2.5 h-3.5 w-3.5 text-[var(--text-muted)]" />
                <input
                  type="text"
                  placeholder="Search findings, lesions..."
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  className="rounded-lg bg-[var(--bg-card)] border border-[var(--border-color)] pl-8 pr-3 py-1 text-xs text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:outline-none focus:border-[var(--color-secondary)] w-44"
                />
              </div>

              {/* Reset Filters */}
              {isFilterActive && (
                <button
                  type="button"
                  onClick={onResetFilters}
                  className="flex items-center gap-1 px-2.5 py-1 rounded-lg bg-[var(--bg-card)] border border-[var(--border-color)] text-[var(--color-reject)] hover:bg-[var(--color-reject-bg)] text-xs font-medium transition-colors"
                >
                  <X className="h-3 w-3" />
                  <span>Reset Filters</span>
                </button>
              )}
            </div>

            {/* Jump by ID Form */}
            <form onSubmit={onJump} className="flex items-center gap-1.5">
              <input
                type="text"
                placeholder="Jump ID (e.g. img00081)"
                value={jumpId}
                onChange={(e) => setJumpId(e.target.value)}
                className="rounded-lg bg-[var(--bg-card)] border border-[var(--border-color)] px-2.5 py-1 text-xs text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:outline-none focus:border-[var(--color-secondary)] w-36 font-mono"
              />
              <button
                type="submit"
                className="px-3 py-1 rounded-lg bg-[var(--color-secondary)] text-white text-xs font-semibold shadow-sm hover:bg-[var(--color-secondary-hover)] transition-colors"
              >
                Go
              </button>
            </form>
          </div>
        </div>
      )}
    </header>
  );
};
