'use client';

import React, { useState, useEffect, useCallback, useRef } from 'react';
import {
  AlertCircle,
  Stethoscope,
  FileCheck,
} from 'lucide-react';
import { DatasetItem, DoctorReview, ReviewStats } from '@/lib/types';
import { Header } from '@/components/Header';
import { ImageViewer } from '@/components/ImageViewer';
import { AssessmentCard } from '@/components/AssessmentCard';
import { QASection } from '@/components/QASection';
import { DecisionConsole } from '@/components/DecisionConsole';
import { ReviewStatsModal } from '@/components/ReviewStatsModal';
import { ShortcutsModal } from '@/components/ShortcutsModal';
import { StartSessionModal } from '@/components/StartSessionModal';
import { ChatGPTChanges } from '@/components/ChatGPTChanges';

export default function DoctorReviewPage() {
  // Theme state: 'light' (Palette 1 Crisp Canvas) | 'dark' (Palette 1 Midnight)
  const [theme, setTheme] = useState<'light' | 'dark'>('light');

  // Navigation & Data state
  const [items, setItems] = useState<DatasetItem[]>([]);
  const [currentIndex, setCurrentIndex] = useState<number>(0);
  const [loading, setLoading] = useState<boolean>(true);
  const [isRefreshing, setIsRefreshing] = useState<boolean>(false);
  const [currentItemDetail, setCurrentItemDetail] = useState<DatasetItem | null>(null);
  const [detailLoading, setDetailLoading] = useState<boolean>(false);

  // Tab state in right review station: 'verdict' | 'qa'
  const [activeTab, setActiveTab] = useState<'verdict' | 'qa' | 'changes'>('verdict');

  // Filter drawer state
  const [showFilters, setShowFilters] = useState<boolean>(false);
  const [splitFilter, setSplitFilter] = useState<string>('all');
  const [diseaseFilter, setDiseaseFilter] = useState<string>('all');
  const [statusFilter, setStatusFilter] = useState<string>('all');
  const [changeFilter, setChangeFilter] = useState<string>('all');
  const [changesAvailable, setChangesAvailable] = useState(true);
  const datasetRequest = useRef(0);
  const [searchQuery, setSearchQuery] = useState<string>('');
  const [jumpId, setJumpId] = useState<string>('');

  // Doctor Profile & Reviews state
  const [doctorName, setDoctorName] = useState<string>('');
  const [doctorTitle, setDoctorTitle] = useState<string>('');
  const [reviews, setReviews] = useState<Record<string, DoctorReview>>({});
  const [stats, setStats] = useState<ReviewStats | null>(null);

  // Modals state
  const [showSessionModal, setShowSessionModal] = useState<boolean>(false);
  const [showStatsModal, setShowStatsModal] = useState<boolean>(false);
  const [showShortcutsModal, setShowShortcutsModal] = useState<boolean>(false);

  // Initialize theme & doctor profile from localStorage
  useEffect(() => {
    try {
      const savedTheme = localStorage.getItem('smartvet_theme') as 'light' | 'dark' | null;
      if (savedTheme === 'light' || savedTheme === 'dark') {
        setTheme(savedTheme);
        if (savedTheme === 'dark') {
          document.documentElement.classList.add('dark');
        } else {
          document.documentElement.classList.remove('dark');
        }
      } else {
        setTheme('light');
        document.documentElement.classList.remove('dark');
      }

      const savedName = localStorage.getItem('smartvet_doctor_name');
      const savedTitle = localStorage.getItem('smartvet_doctor_title');
      if (savedName) {
        setDoctorName(savedName);
        if (savedTitle) setDoctorTitle(savedTitle);
      } else {
        setShowSessionModal(true);
      }
    } catch {
      setShowSessionModal(true);
    }
  }, []);

  const handleToggleTheme = () => {
    const nextTheme = theme === 'dark' ? 'light' : 'dark';
    setTheme(nextTheme);
    try {
      localStorage.setItem('smartvet_theme', nextTheme);
    } catch {}
    if (nextTheme === 'dark') {
      document.documentElement.classList.add('dark');
    } else {
      document.documentElement.classList.remove('dark');
    }
  };

  const handleStartSession = (name: string, title: string) => {
    setDoctorName(name);
    setDoctorTitle(title);
    setShowSessionModal(false);
    try {
      localStorage.setItem('smartvet_doctor_name', name);
      localStorage.setItem('smartvet_doctor_title', title);
    } catch {}
  };

  // Fetch Dataset Items & Reviews
  const fetchDataset = useCallback(async () => {
    const request = ++datasetRequest.current;
    try {
      setIsRefreshing(true);
      const revResp = await fetch('/api/reviews');
      if (revResp.ok) {
        const revData = await revResp.json();
        setReviews(revData.reviews || {});
        setStats(revData.stats || null);
      }

      const params = new URLSearchParams({
        split: splitFilter,
        disease: diseaseFilter,
        status: statusFilter,
        changes: changeFilter,
        search: searchQuery,
        limit: '2500',
      });

      const resp = await fetch(`/api/dataset?${params.toString()}`);
      if (resp.ok && request === datasetRequest.current) {
        const data = await resp.json();
        if (request !== datasetRequest.current) return;
        setItems(data.items || []);
        setChangesAvailable(data.changes_available ?? false);
        setCurrentIndex(0);
      }
    } catch (e) {
      console.error('Fetch dataset error:', e);
    } finally {
      if (request === datasetRequest.current) {
        setLoading(false);
        setIsRefreshing(false);
      }
    }
  }, [splitFilter, diseaseFilter, statusFilter, changeFilter, searchQuery]);

  useEffect(() => {
    fetchDataset();
  }, [fetchDataset]);

  const currentItem = items[currentIndex] || null;

  // Fetch details and QAs for currently active item
  useEffect(() => {
    if (!currentItem) {
      setCurrentItemDetail(null);
      return;
    }

    let isMounted = true;
    setCurrentItemDetail(null);
    setDetailLoading(true);

    fetch(`/api/dataset?id=${currentItem.id}&include_qa=true`)
      .then((res) => res.json())
      .then((data) => {
        if (isMounted && data.item) {
          setCurrentItemDetail(data.item);
        }
      })
      .catch((err) => console.error('Error fetching detail:', err))
      .finally(() => {
        if (isMounted) setDetailLoading(false);
      });

    return () => {
      isMounted = false;
    };
  }, [currentItem?.id]);

  // Preload next image into browser cache
  useEffect(() => {
    if (items.length > currentIndex + 1) {
      const nextItem = items[currentIndex + 1];
      const img = new Image();
      img.src = `/api/image?id=${nextItem.id}`;
    }
  }, [items, currentIndex]);

  // Save Doctor Verdict for current sample
  const handleSaveVerdict = async (review: DoctorReview) => {
    try {
      setReviews((prev) => ({
        ...prev,
        [review.image_id]: review,
      }));

      if (currentItemDetail && currentItemDetail.id === review.image_id) {
        setCurrentItemDetail({
          ...currentItemDetail,
          review,
        });
      }

      const resp = await fetch('/api/reviews', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(review),
      });

      if (resp.ok) {
        const data = await resp.json();
        if (data.stats) setStats(data.stats);
      }
    } catch (e) {
      console.error('Save review error:', e);
    }
  };

  // Toggle individual QA verdict
  const handleToggleQAVerdict = (
    index: number,
    qaVerdict: 'accepted' | 'rejected',
    note?: string
  ) => {
    if (!currentItem) return;
    if (!doctorName.trim()) {
      setShowSessionModal(true);
      return;
    }

    const currentRev = reviews[currentItem.id] || {
      image_id: currentItem.id,
      verdict: 'flagged',
      doctor_name: doctorName,
      doctor_title: doctorTitle,
      timestamp: new Date().toISOString(),
      rejection_reasons: [],
      clinical_notes: '',
      qa_verdicts: {},
    };

    const currentQaVerdicts = { ...(currentRev.qa_verdicts || {}) };
    if (qaVerdict === ('unreviewed' as any)) {
      delete currentQaVerdicts[index];
    } else {
      currentQaVerdicts[index] = { verdict: qaVerdict, note };
    }

    const updatedReview: DoctorReview = {
      ...currentRev,
      qa_verdicts: currentQaVerdicts,
    };

    handleSaveVerdict(updatedReview);
  };

  // Navigation handlers
  const handleNext = useCallback(() => {
    if (currentIndex < items.length - 1) {
      setCurrentIndex((prev) => prev + 1);
    }
  }, [currentIndex, items.length]);

  const handlePrev = useCallback(() => {
    if (currentIndex > 0) {
      setCurrentIndex((prev) => prev - 1);
    }
  }, [currentIndex]);

  // Direct ID Jump
  const handleJump = (e: React.FormEvent) => {
    e.preventDefault();
    if (!jumpId.trim()) return;
    const target = jumpId.trim().toLowerCase();
    const idx = items.findIndex((it) => it.id.toLowerCase() === target);
    if (idx !== -1) {
      setCurrentIndex(idx);
      setJumpId('');
    } else {
      alert(`Image ID "${jumpId}" not found in current set.`);
    }
  };

  const handleResetFilters = () => {
    setSplitFilter('all');
    setDiseaseFilter('all');
    setStatusFilter('all');
    setChangeFilter('all');
    setSearchQuery('');
  };

  // Global Keyboard Shortcuts
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement;
      if (['INPUT', 'TEXTAREA', 'SELECT', 'BUTTON'].includes(target.tagName)) {
        return;
      }

      if (e.key === 'ArrowRight' || e.key === 'n' || e.key === 'N') {
        e.preventDefault();
        handleNext();
      } else if (e.key === 'ArrowLeft' || e.key === 'p' || e.key === 'P') {
        e.preventDefault();
        handlePrev();
      } else if (e.key === 'a' || e.key === 'A') {
        e.preventDefault();
        if (!doctorName.trim()) {
          setShowSessionModal(true);
          return;
        }
        if (currentItem) {
          handleSaveVerdict({
            image_id: currentItem.id,
            verdict: 'accepted',
            doctor_name: doctorName,
            doctor_title: doctorTitle,
            timestamp: new Date().toISOString(),
            rejection_reasons: [],
            clinical_notes: currentItemDetail?.review?.clinical_notes || '',
            qa_verdicts: currentItemDetail?.review?.qa_verdicts,
          });
        }
      } else if (e.key === 'r' || e.key === 'R') {
        e.preventDefault();
        if (!doctorName.trim()) {
          setShowSessionModal(true);
          return;
        }
        if (currentItem) {
          handleSaveVerdict({
            image_id: currentItem.id,
            verdict: 'rejected',
            doctor_name: doctorName,
            doctor_title: doctorTitle,
            timestamp: new Date().toISOString(),
            rejection_reasons: currentItemDetail?.review?.rejection_reasons?.length
              ? currentItemDetail.review.rejection_reasons
              : ['wrong_diagnosis'],
            clinical_notes: currentItemDetail?.review?.clinical_notes || '',
            qa_verdicts: currentItemDetail?.review?.qa_verdicts,
          });
        }
      } else if (e.key === 'f' || e.key === 'F') {
        e.preventDefault();
        if (!doctorName.trim()) {
          setShowSessionModal(true);
          return;
        }
        if (currentItem) {
          handleSaveVerdict({
            image_id: currentItem.id,
            verdict: 'flagged',
            doctor_name: doctorName,
            doctor_title: doctorTitle,
            timestamp: new Date().toISOString(),
            rejection_reasons: [],
            clinical_notes: currentItemDetail?.review?.clinical_notes || '',
            qa_verdicts: currentItemDetail?.review?.qa_verdicts,
          });
        }
      } else if (e.key === 'Escape') {
        if (doctorName.trim()) {
          setShowSessionModal(false);
        }
        setShowStatsModal(false);
        setShowShortcutsModal(false);
      }
    };

    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [handleNext, handlePrev, currentItem, currentItemDetail, doctorName, doctorTitle]);

  const activeReview = currentItem ? reviews[currentItem.id] : undefined;

  return (
    <div className="flex min-h-screen flex-col bg-[var(--bg-app)] text-[var(--text-primary)] transition-colors duration-200">
      {/* Unified Slim Header with Integrated Navigation & Collapsible Filters */}
      <Header
        stats={stats}
        doctorName={doctorName}
        doctorTitle={doctorTitle}
        theme={theme}
        onToggleTheme={handleToggleTheme}
        onOpenSessionModal={() => setShowSessionModal(true)}
        onOpenStats={() => setShowStatsModal(true)}
        onOpenShortcuts={() => setShowShortcutsModal(true)}
        onRefresh={fetchDataset}
        isRefreshing={isRefreshing}
        currentIndex={currentIndex}
        totalItems={items.length}
        currentDisease={currentItem?.disease}
        onNext={handleNext}
        onPrev={handlePrev}
        hasNext={currentIndex < items.length - 1}
        hasPrev={currentIndex > 0}
        showFilters={showFilters}
        onToggleFilters={() => setShowFilters(!showFilters)}
        splitFilter={splitFilter}
        setSplitFilter={setSplitFilter}
        diseaseFilter={diseaseFilter}
        setDiseaseFilter={setDiseaseFilter}
        statusFilter={statusFilter}
        setStatusFilter={setStatusFilter}
        changeFilter={changeFilter}
        setChangeFilter={setChangeFilter}
        searchQuery={searchQuery}
        setSearchQuery={setSearchQuery}
        jumpId={jumpId}
        setJumpId={setJumpId}
        onJump={handleJump}
        onResetFilters={handleResetFilters}
      />

      {/* Main Workspace (Clean, Low-Cognitive-Load Clinical Station) */}
      <main className="flex-1 p-3 lg:p-5 max-w-[1750px] w-full mx-auto">
        {loading ? (
          <div className="flex h-96 items-center justify-center">
            <div className="flex flex-col items-center gap-3 text-[var(--text-secondary)]">
              <div className="h-10 w-10 animate-spin rounded-full border-3 border-[var(--color-secondary)] border-t-transparent" />
              <p className="text-sm font-medium">Loading SmartVet VQA dataset...</p>
            </div>
          </div>
        ) : items.length === 0 ? (
          <div className="flex h-96 flex-col items-center justify-center rounded-2xl border border-[var(--border-color)] bg-[var(--bg-card)] p-8 text-center text-[var(--text-secondary)]">
            <AlertCircle className="h-12 w-12 text-[var(--text-muted)] mb-3" />
            <h3 className="text-base font-semibold text-[var(--text-primary)]">No samples found</h3>
            <p className="text-xs text-[var(--text-muted)] mt-1 max-w-sm">
              {changesAvailable
                ? 'No dataset records matched your current filters. Try resetting the filters.'
                : 'The ChatGPT change log is unavailable. Reset the filters to browse the dataset.'}
            </p>
            <button
              onClick={handleResetFilters}
              className="mt-4 px-4 py-2 rounded-xl bg-[var(--color-secondary)] hover:bg-[var(--color-secondary-hover)] text-white text-xs font-medium transition-colors"
            >
              Reset All Filters
            </button>
          </div>
        ) : (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
            {/* Left Column: Visual Clinical Inspection (6 cols) */}
            <div className="lg:col-span-6 space-y-3">
              <ImageViewer
                item={currentItem}
                onNext={handleNext}
                onPrev={handlePrev}
                hasNext={currentIndex < items.length - 1}
                hasPrev={currentIndex > 0}
              />
              <AssessmentCard item={currentItemDetail || currentItem} />
            </div>

            {/* Right Column: Focused Clinical Review Station (6 cols) */}
            <div className="lg:col-span-6 rounded-2xl border border-[var(--border-color)] bg-[var(--bg-card)] shadow-sm overflow-hidden flex flex-col min-h-[520px] transition-colors">
              {/* Tab Navigation Header */}
              <div className="flex flex-wrap items-center justify-between border-b border-[var(--border-color)] px-4 bg-[var(--bg-muted)]/60">
                <div className="flex flex-wrap items-center gap-1">
                  <button
                    type="button"
                    onClick={() => setActiveTab('verdict')}
                    className={`flex items-center gap-2 py-3 px-3 text-xs font-semibold border-b-2 transition-all cursor-pointer ${
                      activeTab === 'verdict'
                        ? 'border-[var(--color-secondary)] text-[var(--color-secondary)] bg-[var(--bg-card)]'
                        : 'border-transparent text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
                    }`}
                  >
                    <Stethoscope className="h-4 w-4" />
                    <span>Doctor Decision & Clinical Review</span>
                    {activeReview?.verdict && (
                      <span
                        className={`text-[10px] px-1.5 py-0.2 rounded-full font-bold uppercase ${
                          activeReview.verdict === 'accepted'
                            ? 'bg-[var(--color-accept-bg)] text-[var(--color-accept)]'
                            : activeReview.verdict === 'rejected'
                            ? 'bg-[var(--color-reject-bg)] text-[var(--color-reject)]'
                            : 'bg-[var(--color-flag-bg)] text-[var(--color-flag)]'
                        }`}
                      >
                        {activeReview.verdict}
                      </span>
                    )}
                  </button>
                  <button
                    type="button"
                    onClick={() => setActiveTab('changes')}
                    aria-pressed={activeTab === 'changes'}
                    className={`py-3 px-3 text-xs font-semibold border-b-2 transition-colors cursor-pointer ${
                      activeTab === 'changes'
                        ? 'border-[var(--color-secondary)] text-[var(--color-secondary)] bg-[var(--bg-card)]'
                        : 'border-transparent text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
                    }`}
                  >
                    ChatGPT Changes ({currentItem.chatgpt_review?.changed_answers ?? 0})
                  </button>

                  <button
                    type="button"
                    onClick={() => setActiveTab('qa')}
                    className={`flex items-center gap-1.5 py-3 px-3 text-xs font-semibold border-b-2 transition-all cursor-pointer ${
                      activeTab === 'qa'
                        ? 'border-[var(--color-secondary)] text-[var(--color-secondary)] bg-[var(--bg-card)]'
                        : 'border-transparent text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
                    }`}
                  >
                    <FileCheck className="h-4 w-4" />
                    <span>VQA Pairs ({currentItemDetail?.qas?.length || 0})</span>
                  </button>
                </div>

                <span className="text-[11px] font-mono text-[var(--text-muted)] hidden sm:inline">
                  [A] Accept · [R] Reject · [→] Next
                </span>
              </div>

              {/* Tab Content Area */}
              <div className="p-4 flex-1 flex flex-col justify-between">
                {activeTab === 'verdict' ? (
                  <DecisionConsole
                    item={currentItem}
                    detailItem={currentItemDetail}
                    currentReview={activeReview}
                    onSaveVerdict={handleSaveVerdict}
                    onNext={handleNext}
                    onPrev={handlePrev}
                    doctorName={doctorName}
                    doctorTitle={doctorTitle}
                    hasNext={currentIndex < items.length - 1}
                    hasPrev={currentIndex > 0}
                    onPromptSession={() => setShowSessionModal(true)}
                  />
                ) : detailLoading || currentItemDetail?.id !== currentItem.id ? (
                  <div className="flex h-64 items-center justify-center">
                    <div className="flex items-center gap-2 text-xs text-[var(--text-secondary)]">
                      <div className="h-5 w-5 animate-spin rounded-full border-2 border-[var(--color-secondary)] border-t-transparent" />
                      <span>Loading QA pairs...</span>
                    </div>
                  </div>
                ) : activeTab === 'changes' ? (
                  <ChatGPTChanges item={currentItemDetail} />
                ) : (
                  <QASection
                    qas={currentItemDetail?.qas || []}
                    qaVerdicts={activeReview?.qa_verdicts}
                    onToggleQAVerdict={handleToggleQAVerdict}
                  />
                )}
              </div>
            </div>
          </div>
        )}
      </main>

      {/* Start Review Session Modal (Required Doctor Name) */}
      <StartSessionModal
        isOpen={showSessionModal}
        currentName={doctorName}
        currentTitle={doctorTitle}
        onStartSession={handleStartSession}
        onClose={() => setShowSessionModal(false)}
        canDismiss={!!doctorName}
      />

      {/* Analytics Modal */}
      <ReviewStatsModal
        stats={stats}
        isOpen={showStatsModal}
        onClose={() => setShowStatsModal(false)}
      />

      {/* Keyboard Shortcuts Modal */}
      <ShortcutsModal
        isOpen={showShortcutsModal}
        onClose={() => setShowShortcutsModal(false)}
      />
    </div>
  );
}
