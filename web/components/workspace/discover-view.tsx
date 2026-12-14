"use client"

import { ArrowUp, Compass, Search } from "lucide-react"
import {
  discoverCategories,
  discoverCategoryLabels,
} from "./constants"
import type { DiscoverCategory, DiscoverPrompt } from "./types"

type DiscoverViewProps = {
  discoverQuery: string
  onDiscoverQueryChange: (value: string) => void
  discoverCategory: "All" | DiscoverCategory
  onDiscoverCategoryChange: (category: "All" | DiscoverCategory) => void
  visibleDiscoverPrompts: DiscoverPrompt[]
  onUsePrompt: (prompt: string) => void
}

export function DiscoverView({
  discoverQuery,
  onDiscoverQueryChange,
  discoverCategory,
  onDiscoverCategoryChange,
  visibleDiscoverPrompts,
  onUsePrompt,
}: DiscoverViewProps) {
  return (
    <section className="discover-view">
      <div className="discover-content">
        <div className="discover-heading">
          <span className="discover-eyebrow">工作区</span>
          <h1>
            <Compass size={24} />
            发现
          </h1>
          <p>从精选提示开始，快速梳理你的研究问题。</p>
        </div>

        <label className="discover-search">
          <Search size={16} />
          <input
            aria-label="搜索提示词"
            value={discoverQuery}
            placeholder="搜索研究提示词…"
            onChange={(event) => onDiscoverQueryChange(event.target.value)}
          />
        </label>

        <div className="discover-categories" aria-label="提示词类别">
          {discoverCategories.map((category) => (
            <button
              className={
                discoverCategory === category
                  ? "discover-category active"
                  : "discover-category"
              }
              type="button"
              key={category}
              aria-pressed={discoverCategory === category}
              onClick={() => onDiscoverCategoryChange(category)}
            >
              {discoverCategoryLabels[category]}
            </button>
          ))}
        </div>

        <div className="discover-results-heading">
          <span>精选提示词</span>
          <small>共 {visibleDiscoverPrompts.length} 条</small>
        </div>

        {visibleDiscoverPrompts.length === 0 ? (
          <div className="discover-empty">
            <Search size={24} />
            <h2>没有找到匹配的提示词</h2>
            <p>试试更换关键词或类别。</p>
          </div>
        ) : (
          <div className="discover-grid">
            {visibleDiscoverPrompts.map((item) => {
              const Icon = item.icon

              return (
                <article className="discover-card" key={item.title}>
                  <div className="discover-card-heading">
                    <span className="discover-card-icon">
                      <span
                        className={`discover-card-icon-tone ${item.category.toLowerCase()}`}
                      >
                        <Icon size={17} />
                      </span>
                    </span>
                    <span className="discover-card-category">
                      {discoverCategoryLabels[item.category]}
                    </span>
                  </div>
                  <h2>{item.title}</h2>
                  <p>{item.description}</p>
                  <button
                    className="discover-use-button"
                    type="button"
                    onClick={() => onUsePrompt(item.prompt)}
                  >
                    <span>使用此提示</span>
                    <ArrowUp size={14} />
                  </button>
                </article>
              )
            })}
          </div>
        )}
      </div>
    </section>
  )
}
