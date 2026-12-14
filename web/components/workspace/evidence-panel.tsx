"use client"

import { BookOpen, ExternalLink } from "lucide-react"
import type {
  EvidenceClaim,
  EvidencePassage,
  EvidenceResponse,
  EvidenceSource,
} from "../../lib/evidence-api"
import { evidenceClaimStatus, evidencePercent } from "./helpers"

export function EvidencePanel({
  evidence,
  fallbackSources,
}: {
  evidence: EvidenceResponse | null
  fallbackSources: EvidenceSource[]
}) {
  const sources = evidence?.sources.length
    ? evidence.sources
    : fallbackSources
  const claims = evidence?.claims ?? []
  const passages = evidence?.passages ?? []
  const quality = evidence?.quality_summary ?? {}
  const overallScore = evidencePercent(
    quality.overall_score ?? quality.quality_overall_score,
  )
  const citationCoverage = evidencePercent(
    quality.citation_coverage ?? quality.citation_coverage_score,
  )
  const sourceCount = Number(quality.source_count)
  const gapCount = Number(quality.gap_count)
  const missingTopics = Array.isArray(quality.missing_topics)
    ? quality.missing_topics.map(String).filter(Boolean)
    : []
  const hasQuality =
    overallScore !== undefined ||
    citationCoverage !== undefined ||
    Number.isFinite(sourceCount) ||
    Number.isFinite(gapCount) ||
    typeof quality.summary === "string" ||
    missingTopics.length > 0

  if (sources.length === 0 && claims.length === 0 && passages.length === 0 && !hasQuality) {
    return null
  }

  return (
    <section
      id="evidence-sources"
      className="evidence-tray"
      aria-label="证据与来源"
    >
      <div className="evidence-header">
        <span>
          <BookOpen size={14} />
          证据与来源
        </span>
        <span>
          {sources.length > 0 ? `${sources.length} 个来源` : "研究证据"}
        </span>
      </div>

      {hasQuality && (
        <div className="evidence-quality-summary">
          {overallScore !== undefined && (
            <span>
              <strong>{overallScore}%</strong>
              综合质量
            </span>
          )}
          {citationCoverage !== undefined && (
            <span>
              <strong>{citationCoverage}%</strong>
              引用覆盖
            </span>
          )}
          {Number.isFinite(sourceCount) && (
            <span>
              <strong>{sourceCount}</strong>
              已引用来源
            </span>
          )}
          {Number.isFinite(gapCount) && gapCount > 0 && (
            <span className="evidence-quality-warning">
              <strong>{gapCount}</strong>
              个待补充问题
            </span>
          )}
        </div>
      )}

      {typeof quality.summary === "string" && quality.summary.trim() && (
        <p className="evidence-quality-note">{quality.summary}</p>
      )}

      {missingTopics.length > 0 && (
        <div className="evidence-missing-topics">
          待补充：{missingTopics.join("、")}
        </div>
      )}

      {claims.length > 0 && (
        <details className="evidence-section" open>
          <summary>
            <span>主张核验</span>
            <small>{claims.length} 条</small>
          </summary>
          <div className="evidence-claims">
            {claims.map((claim: EvidenceClaim, index) => {
              const status = evidenceClaimStatus(claim.status)
              const score = evidencePercent(claim.score)

              return (
                <article className="evidence-claim" key={`${claim.claim}-${index}`}>
                  <div className="evidence-claim-heading">
                    <strong>{claim.claim}</strong>
                    <span className={`evidence-claim-status ${status.className}`}>
                      {status.label}
                    </span>
                  </div>
                  {(score !== undefined || claim.notes) && (
                    <div className="evidence-claim-meta">
                      {score !== undefined && <span>匹配度 {score}%</span>}
                      {claim.notes && <span>{claim.notes}</span>}
                    </div>
                  )}
                  {claim.evidence_passages.length > 0 && (
                    <div className="evidence-claim-quotes">
                      {claim.evidence_passages.slice(0, 3).map((passage, passageIndex) => (
                        <blockquote key={`${passage.snippet_hash ?? passage.url}-${passageIndex}`}>
                          {passage.quote || "已关联证据片段"}
                        </blockquote>
                      ))}
                    </div>
                  )}
                </article>
              )
            })}
          </div>
        </details>
      )}

      {passages.length > 0 && (
        <details className="evidence-section">
          <summary>
            <span>证据片段</span>
            <small>{passages.length} 条</small>
          </summary>
          <div className="evidence-passages">
            {passages.slice(0, 12).map((passage: EvidencePassage, index) => (
              <article className="evidence-passage" key={`${passage.snippet_hash ?? passage.url}-${index}`}>
                <div className="evidence-passage-heading">
                  <strong>{passage.heading || passage.page_title || `证据片段 ${index + 1}`}</strong>
                  <a href={passage.url} target="_blank" rel="noreferrer" title="打开来源">
                    <ExternalLink size={13} />
                  </a>
                </div>
                <p>{passage.quote || passage.text}</p>
              </article>
            ))}
          </div>
        </details>
      )}

      {sources.length > 0 && (
        <div className="evidence-list">
          {sources.map((source, index) => (
            <a
              className="evidence-item"
              href={source.rawUrl || source.url}
              id={`evidence-source-${index + 1}`}
              target="_blank"
              rel="noreferrer"
              key={source.url}
            >
              <span className="evidence-item-copy">
                <strong>{source.title || source.domain || source.url}</strong>
                <small>{source.domain || source.url}</small>
              </span>
              <ExternalLink size={14} />
            </a>
          ))}
        </div>
      )}
    </section>
  )
}
