"use client"

import { Maximize2, Minimize2, PanelRight, X } from "lucide-react"
import type { RefObject } from "react"
import {
  savedArtifactSourceKey,
  type GeneratedArtifact,
} from "../../lib/saved-artifacts"
import { GeneratedArtifactList } from "./generated-artifact-list"

type ArtifactsPanelsProps = {
  artifacts: GeneratedArtifact[]
  activeThreadId: string | null
  panelOpen: boolean
  fullscreenOpen: boolean
  savedArtifactsLoaded: boolean
  savedArtifactKeys: Set<string>
  fullscreenTriggerRef: RefObject<HTMLButtonElement>
  fullscreenCloseRef: RefObject<HTMLButtonElement>
  onClosePanel: () => void
  onOpenFullscreen: () => void
  onCloseFullscreen: () => void
  onSaveArtifact: (artifact: GeneratedArtifact) => void
}

export function ArtifactsPanels({
  artifacts,
  activeThreadId,
  panelOpen,
  fullscreenOpen,
  savedArtifactsLoaded,
  savedArtifactKeys,
  fullscreenTriggerRef,
  fullscreenCloseRef,
  onClosePanel,
  onOpenFullscreen,
  onCloseFullscreen,
  onSaveArtifact,
}: ArtifactsPanelsProps) {
  if (artifacts.length === 0) {
    return null
  }

  const isSaved = (artifact: GeneratedArtifact) =>
    savedArtifactKeys.has(savedArtifactSourceKey(artifact.id, activeThreadId))

  return (
    <>
      {panelOpen && (
        <aside className="artifacts-panel" aria-label="生成制品面板">
          <header className="artifacts-panel-header">
            <div className="artifacts-panel-title">
              <PanelRight size={16} />
              <div>
                <strong>生成制品</strong>
                <small>{artifacts.length} 项</small>
              </div>
            </div>
            <div className="artifacts-panel-controls">
              <button
                ref={fullscreenTriggerRef}
                className="artifacts-panel-close"
                type="button"
                title="全屏查看生成制品"
                aria-label="全屏查看生成制品"
                aria-haspopup="dialog"
                onClick={onOpenFullscreen}
              >
                <Maximize2 size={15} />
              </button>
              <button
                className="artifacts-panel-close"
                type="button"
                title="关闭生成制品"
                aria-label="关闭生成制品"
                onClick={onClosePanel}
              >
                <X size={15} />
              </button>
            </div>
          </header>
          <div className="artifacts-panel-list">
            <GeneratedArtifactList
              artifacts={artifacts}
              canSave={savedArtifactsLoaded}
              isSaved={isSaved}
              onSave={onSaveArtifact}
            />
          </div>
        </aside>
      )}

      {fullscreenOpen && (
        <section
          className="artifacts-fullscreen"
          role="dialog"
          aria-modal="true"
          aria-label="生成制品全屏查看"
        >
          <header className="artifacts-fullscreen-header">
            <div className="artifacts-panel-title">
              <PanelRight size={17} />
              <div>
                <strong>生成制品</strong>
                <small>{artifacts.length} 项</small>
              </div>
            </div>
            <button
              ref={fullscreenCloseRef}
              className="artifacts-panel-close"
              type="button"
              title="退出全屏"
              aria-label="退出全屏"
              onClick={() => {
                onCloseFullscreen()
                window.requestAnimationFrame(() =>
                  fullscreenTriggerRef.current?.focus(),
                )
              }}
            >
              <Minimize2 size={16} />
            </button>
          </header>
          <div className="artifacts-fullscreen-list">
            <GeneratedArtifactList
              artifacts={artifacts}
              canSave={savedArtifactsLoaded}
              isSaved={isSaved}
              onSave={onSaveArtifact}
            />
          </div>
        </section>
      )}
    </>
  )
}
