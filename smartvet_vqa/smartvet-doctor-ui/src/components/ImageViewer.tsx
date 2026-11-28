'use client';

import React, { useState, useRef, useEffect } from 'react';
import {
  ZoomIn,
  ZoomOut,
  RotateCw,
  Sun,
  Maximize2,
  Minimize2,
  RefreshCcw,
  Sparkles,
  Info,
  AlertCircle,
  ChevronLeft,
  ChevronRight,
} from 'lucide-react';
import { DatasetItem } from '@/lib/types';

interface ImageViewerProps {
  item: DatasetItem | null;
  onPreloadNext?: () => void;
  onNext?: () => void;
  onPrev?: () => void;
  hasNext?: boolean;
  hasPrev?: boolean;
}

export const ImageViewer: React.FC<ImageViewerProps> = ({
  item,
  onNext,
  onPrev,
  hasNext = true,
  hasPrev = false,
}) => {
  const [zoom, setZoom] = useState(1);
  const [rotation, setRotation] = useState(0);
  const [brightness, setBrightness] = useState(100);
  const [contrast, setContrast] = useState(100);
  const [isFullscreen, setIsFullscreen] = useState(false);
  const [isLoaded, setIsLoaded] = useState(false);
  const [hasError, setHasError] = useState(false);
  const [showFilters, setShowFilters] = useState(false);

  const containerRef = useRef<HTMLDivElement>(null);

  // Reset adjustments when item changes
  useEffect(() => {
    setZoom(1);
    setRotation(0);
    setBrightness(100);
    setContrast(100);
    setIsLoaded(false);
    setHasError(false);
  }, [item?.id]);

  if (!item) {
    return (
      <div className="flex h-full min-h-[450px] items-center justify-center rounded-2xl border border-[var(--border-color)] bg-[var(--bg-card)] p-8 text-center text-[var(--text-secondary)]">
        <div>
          <Info className="mx-auto h-8 w-8 text-[var(--text-muted)] mb-2" />
          <p className="text-sm">No image selected</p>
        </div>
      </div>
    );
  }

  const handleZoomIn = () => setZoom((prev) => Math.min(prev + 0.3, 3.5));
  const fillCanvas = item.id === 'review-healthy-001';
  const handleZoomOut = () => setZoom((prev) => Math.max(prev - 0.3, 0.7));
  const handleRotate = () => setRotation((prev) => (prev + 90) % 360);
  const handleReset = () => {
    setZoom(1);
    setRotation(0);
    setBrightness(100);
    setContrast(100);
  };

  const toggleFullscreen = () => {
    if (!containerRef.current) return;
    if (!document.fullscreenElement) {
      containerRef.current.requestFullscreen().catch((err) => console.error(err));
      setIsFullscreen(true);
    } else {
      document.exitFullscreen().catch((err) => console.error(err));
      setIsFullscreen(false);
    }
  };

  const diseaseStyles = {
    LSD: 'bg-[var(--color-primary-subtle)] text-[var(--color-primary)] border-[var(--color-primary)]/40',
    FMD: 'bg-[var(--color-flag-bg)] text-[var(--color-flag)] border-[var(--color-flag-border)]',
    Healthy: 'bg-[var(--color-accept-bg)] text-[var(--color-accept)] border-[var(--color-accept-border)]',
  }[item.disease] || 'bg-[var(--bg-muted)] text-[var(--text-primary)] border-[var(--border-color)]';

  return (
    <div
      ref={containerRef}
      className={`relative flex flex-col rounded-2xl border border-[var(--border-color)] bg-[var(--bg-card)] overflow-hidden shadow-sm transition-colors ${
        isFullscreen ? 'h-screen w-screen p-4' : 'h-full min-h-[500px]'
      }`}
    >
      {/* Top Metadata Header */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-color)] bg-[var(--bg-muted)]/80 px-4 py-2.5 backdrop-blur-sm z-10">
        <div className="flex items-center gap-2">
          <span className="font-mono text-xs font-bold text-[var(--text-primary)] bg-[var(--bg-card)] px-2 py-0.5 rounded border border-[var(--border-color)]">
            {item.id}
          </span>
          <span className={`text-xs font-semibold px-2.5 py-0.5 rounded-full border ${diseaseStyles}`}>
            {item.disease === 'LSD'
              ? 'Lumpy Skin Disease (LSD)'
              : item.disease === 'FMD'
              ? 'Foot-and-Mouth Disease (FMD)'
              : 'Healthy Cattle Control'}
          </span>
          <span className="text-[11px] font-mono text-[var(--text-secondary)] bg-[var(--bg-card)] px-2 py-0.5 rounded border border-[var(--border-color)] capitalize">
            {item.region || 'Region Unspecified'}
          </span>
          <span className="text-[11px] font-mono uppercase text-[var(--text-muted)] bg-[var(--bg-card)] px-1.5 py-0.5 rounded border border-[var(--border-color)]">
            {item.split}
          </span>
        </div>

        {/* Quality indicator & Quick Next Button */}
        <div className="flex items-center gap-2 text-xs">
          <span className="text-[var(--text-muted)] text-[11px]">Quality:</span>
          <span
            className={`font-semibold capitalize px-2 py-0.5 rounded text-[11px] ${
              item.image_quality === 'good'
                ? 'text-[var(--color-accept)] bg-[var(--color-accept-bg)] border border-[var(--color-accept-border)]'
                : 'text-[var(--color-flag)] bg-[var(--color-flag-bg)] border border-[var(--color-flag-border)]'
            }`}
          >
            {item.image_quality}
          </span>

          {onNext && (
            <button
              onClick={onNext}
              disabled={!hasNext}
              title="Next Image (Shortcut: → or N)"
              className="ml-1 flex items-center gap-1 px-3 py-1 rounded-lg bg-[var(--color-secondary)] hover:bg-[var(--color-secondary-hover)] text-white text-xs font-semibold shadow-sm disabled:opacity-30 disabled:pointer-events-none transition-all cursor-pointer"
            >
              <span>Next</span>
              <ChevronRight className="h-3.5 w-3.5" />
            </button>
          )}
        </div>
      </div>

      {/* Main Image Canvas with Floating Nav Chevrons */}
      <div className="relative flex-1 flex items-center justify-center overflow-hidden bg-[var(--bg-app)] select-none p-2 group">
        {/* Floating Previous Image Button */}
        {onPrev && (
          <button
            type="button"
            onClick={onPrev}
            disabled={!hasPrev}
            title="Previous Image (← or P)"
            aria-label="Previous Image"
            className="absolute left-3 top-1/2 -translate-y-1/2 z-30 flex h-11 w-11 items-center justify-center rounded-full bg-[var(--bg-card)]/90 text-[var(--text-primary)] border border-[var(--border-color)] shadow-lg hover:scale-110 hover:bg-[var(--bg-card)] disabled:opacity-0 disabled:pointer-events-none transition-all cursor-pointer backdrop-blur-sm"
          >
            <ChevronLeft className="h-6 w-6" />
          </button>
        )}

        {/* Floating Next Image Button */}
        {onNext && (
          <button
            type="button"
            onClick={onNext}
            disabled={!hasNext}
            title="Next Image (→ or N)"
            aria-label="Next Image"
            className="absolute right-3 top-1/2 -translate-y-1/2 z-30 flex h-11 w-11 items-center justify-center rounded-full bg-[var(--color-secondary)] text-white border border-[var(--color-secondary)] shadow-xl hover:scale-110 hover:bg-[var(--color-secondary-hover)] disabled:opacity-0 disabled:pointer-events-none transition-all cursor-pointer"
          >
            <ChevronRight className="h-6 w-6" />
          </button>
        )}
        {!isLoaded && !hasError && (
          <div className="absolute inset-0 flex items-center justify-center bg-[var(--bg-card)]/80 z-20">
            <div className="flex flex-col items-center gap-2 text-xs text-[var(--text-secondary)]">
              <div className="h-8 w-8 animate-spin rounded-full border-2 border-[var(--color-secondary)] border-t-transparent" />
              <span>Loading clinical photograph...</span>
            </div>
          </div>
        )}

        {hasError ? (
          <div className="flex flex-col items-center justify-center p-8 text-center text-[var(--text-secondary)]">
            <AlertCircle className="h-10 w-10 text-[var(--color-reject)] mb-2" />
            <p className="text-sm font-medium text-[var(--text-primary)]">Unable to load image directly</p>
            <p className="text-xs text-[var(--text-muted)] mt-1 max-w-sm">
              Original reference: {item.original_path || item.image_file}
            </p>
          </div>
        ) : (
          <div
            className={`transition-transform duration-150 ease-out flex items-center justify-center ${
              fillCanvas ? 'absolute inset-0' : 'max-h-full max-w-full'
            }`}
            style={{
              transform: `scale(${zoom}) rotate(${rotation}deg)`,
              filter: `brightness(${brightness}%) contrast(${contrast}%)`,
            }}
          >
            <img
              src={`/api/image?id=${item.id}${fillCanvas ? '&v=3' : ''}`}
              alt={`Clinical presentation ${item.id}`}
              className={fillCanvas
                ? 'h-full w-full object-cover'
                : 'max-h-[500px] w-auto max-w-full object-contain rounded-lg shadow-md transition-all'}
              onLoad={() => setIsLoaded(true)}
              onError={() => {
                setIsLoaded(true);
                setHasError(true);
              }}
              draggable={false}
            />
          </div>
        )}

        {/* Floating Quick Zoom Indicator */}
        {zoom !== 1 && (
          <div className="absolute bottom-16 right-4 rounded-md bg-[var(--bg-card)]/95 border border-[var(--border-color)] px-2.5 py-1 text-[11px] font-mono text-[var(--color-secondary)] z-20 shadow-sm">
            {Math.round(zoom * 100)}%
          </div>
        )}
      </div>

      {/* Adjustment Sliders Drawer */}
      {showFilters && (
        <div className="border-t border-[var(--border-color)] bg-[var(--bg-card)] px-4 py-2.5 backdrop-blur-md z-20 flex flex-wrap items-center gap-6 text-xs text-[var(--text-primary)]">
          <div className="flex items-center gap-2">
            <Sun className="h-3.5 w-3.5 text-[var(--color-flag)]" />
            <span className="text-[11px] text-[var(--text-secondary)]">Brightness ({brightness}%)</span>
            <input
              type="range"
              min="50"
              max="200"
              value={brightness}
              onChange={(e) => setBrightness(parseInt(e.target.value, 10))}
              className="h-1.5 w-24 accent-[var(--color-secondary)] bg-[var(--bg-muted)] rounded-lg cursor-pointer"
            />
          </div>
          <div className="flex items-center gap-2">
            <Sparkles className="h-3.5 w-3.5 text-[var(--color-secondary)]" />
            <span className="text-[11px] text-[var(--text-secondary)]">Contrast ({contrast}%)</span>
            <input
              type="range"
              min="50"
              max="200"
              value={contrast}
              onChange={(e) => setContrast(parseInt(e.target.value, 10))}
              className="h-1.5 w-24 accent-[var(--color-secondary)] bg-[var(--bg-muted)] rounded-lg cursor-pointer"
            />
          </div>
          <button
            onClick={handleReset}
            className="text-[11px] text-[var(--text-muted)] hover:text-[var(--color-primary)] underline underline-offset-2 ml-auto"
          >
            Reset Filters
          </button>
        </div>
      )}

      {/* Bottom Tool Bar */}
      <div className="flex flex-wrap items-center justify-between border-t border-[var(--border-color)] bg-[var(--bg-muted)] px-4 py-2 backdrop-blur-sm z-10 text-xs">
        {/* Inspection Tools */}
        <div className="flex items-center gap-1.5">
          <button
            onClick={handleZoomIn}
            title="Zoom In (+)"
            className="p-1.5 rounded-lg bg-[var(--bg-card)] border border-[var(--border-color)] text-[var(--text-primary)] hover:bg-[var(--bg-hover)] transition-colors"
          >
            <ZoomIn className="h-4 w-4" />
          </button>
          <button
            onClick={handleZoomOut}
            title="Zoom Out (-)"
            className="p-1.5 rounded-lg bg-[var(--bg-card)] border border-[var(--border-color)] text-[var(--text-primary)] hover:bg-[var(--bg-hover)] transition-colors"
          >
            <ZoomOut className="h-4 w-4" />
          </button>
          <button
            onClick={handleRotate}
            title="Rotate 90°"
            className="p-1.5 rounded-lg bg-[var(--bg-card)] border border-[var(--border-color)] text-[var(--text-primary)] hover:bg-[var(--bg-hover)] transition-colors"
          >
            <RotateCw className="h-4 w-4" />
          </button>
          <button
            onClick={() => setShowFilters(!showFilters)}
            title="Adjust Lighting & Contrast"
            className={`flex items-center gap-1 px-2.5 py-1 rounded-lg border text-xs transition-colors ${
              showFilters
                ? 'bg-[var(--color-secondary-subtle)] border-[var(--color-secondary)] text-[var(--color-secondary)] font-semibold'
                : 'bg-[var(--bg-card)] border border-[var(--border-color)] text-[var(--text-primary)] hover:bg-[var(--bg-hover)]'
            }`}
          >
            <Sun className="h-3.5 w-3.5" />
            <span className="hidden sm:inline">Lighting</span>
          </button>
          {(zoom !== 1 || rotation !== 0 || brightness !== 100 || contrast !== 100) && (
            <button
              onClick={handleReset}
              title="Reset View"
              className="p-1.5 rounded-lg bg-[var(--bg-card)] border border-[var(--border-color)] text-[var(--text-muted)] hover:text-[var(--text-primary)]"
            >
              <RefreshCcw className="h-3.5 w-3.5" />
            </button>
          )}
        </div>

        {/* Provenance File path & Navigation */}
        <div className="flex items-center gap-2">
          {onPrev && (
            <button
              onClick={onPrev}
              disabled={!hasPrev}
              title="Previous Image (← or P)"
              className="flex items-center gap-1 px-2.5 py-1 rounded-lg bg-[var(--bg-card)] border border-[var(--border-color)] text-[var(--text-primary)] hover:bg-[var(--bg-hover)] disabled:opacity-30 text-xs font-medium transition-colors"
            >
              <ChevronLeft className="h-3.5 w-3.5" />
              <span className="hidden sm:inline">Prev</span>
            </button>
          )}

          {onNext && (
            <button
              onClick={onNext}
              disabled={!hasNext}
              title="Next Image (→ or N)"
              className="flex items-center gap-1.5 px-3 py-1 rounded-lg bg-[var(--color-secondary)] hover:bg-[var(--color-secondary-hover)] text-white text-xs font-semibold shadow-sm disabled:opacity-30 transition-colors"
            >
              <span>Next</span>
              <ChevronRight className="h-3.5 w-3.5" />
            </button>
          )}

          <span
            className="text-[11px] font-mono text-[var(--text-muted)] max-w-[150px] sm:max-w-xs truncate hidden md:inline ml-1"
            title={item.original_path || item.image_file}
          >
            {item.image_file}
          </span>
          <button
            onClick={toggleFullscreen}
            title="Fullscreen Mode"
            className="p-1.5 rounded-lg bg-[var(--bg-card)] border border-[var(--border-color)] text-[var(--text-primary)] hover:bg-[var(--bg-hover)] transition-colors ml-1"
          >
            {isFullscreen ? <Minimize2 className="h-4 w-4" /> : <Maximize2 className="h-4 w-4" />}
          </button>
        </div>
      </div>
    </div>
  );
};
