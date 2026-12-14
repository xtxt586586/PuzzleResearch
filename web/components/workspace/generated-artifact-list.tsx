"use client"

import {
  BarChart3,
  BookmarkCheck,
  BookmarkPlus,
  Code2,
  Download,
  FileText,
} from "lucide-react"
import type { GeneratedArtifact } from "../../lib/saved-artifacts"
import { generatedArtifactTypeLabel, resolveApiUrl } from "./helpers"

export function GeneratedArtifactList({
  artifacts,
  canSave = true,
  isSaved,
  onSave,
}: {
  artifacts: GeneratedArtifact[]
  canSave?: boolean
  isSaved?: (artifact: GeneratedArtifact) => boolean
  onSave?: (artifact: GeneratedArtifact) => void
}) {
  if (artifacts.length === 0) {
    return null
  }

  return (
    <div
      className="generated-artifact-list"
      aria-label="生成制品列表"
    >
      {artifacts.map((artifact) => {
        const isVisual =
          (artifact.type === "image" ||
            artifact.type === "chart") &&
          Boolean(artifact.url)

        return (
          <div
            className="generated-artifact"
            key={artifact.id}
          >
            <div className="generated-artifact-heading">
              <span>
                {artifact.type === "code" ? (
                  <Code2 size={14} />
                ) : artifact.type === "chart" ? (
                  <BarChart3 size={14} />
                ) : (
                  <FileText size={14} />
                )}
                <strong>{artifact.title}</strong>
              </span>
              <div className="generated-artifact-actions">
                <small>
                  {generatedArtifactTypeLabel(artifact.type)}
                </small>
                {onSave && (
                  <button
                    className="generated-artifact-save"
                    type="button"
                    title={!canSave ? "正在读取资料库" : isSaved?.(artifact) ? "已保存到资料库" : "保存到资料库"}
                    aria-label={!canSave ? "正在读取资料库" : isSaved?.(artifact) ? "已保存到资料库" : "保存到资料库"}
                    disabled={!canSave || isSaved?.(artifact)}
                    onClick={() => onSave(artifact)}
                  >
                    {isSaved?.(artifact) ? (
                      <BookmarkCheck size={14} />
                    ) : (
                      <BookmarkPlus size={14} />
                    )}
                  </button>
                )}
              </div>
            </div>

            {isVisual && artifact.url && (
              <a
                className="generated-artifact-preview"
                href={resolveApiUrl(artifact.url)}
                target="_blank"
                rel="noreferrer"
              >
                <img
                  src={resolveApiUrl(artifact.url)}
                  alt={artifact.title}
                  loading="lazy"
                />
              </a>
            )}

            {artifact.content && (
              <pre className="generated-artifact-content">
                {artifact.content}
              </pre>
            )}

            {artifact.url && !isVisual && (
              <a
                className="generated-artifact-download"
                href={resolveApiUrl(artifact.url)}
                download
                target="_blank"
                rel="noreferrer"
              >
                <Download size={13} />
                下载制品
              </a>
            )}
          </div>
        )
      })}
    </div>
  )
}
