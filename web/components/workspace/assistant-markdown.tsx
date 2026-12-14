"use client"

import { Check, ChevronDown, ChevronRight, Copy } from "lucide-react"
import {
  Children,
  isValidElement,
  lazy,
  memo,
  Suspense,
  useState,
  type ReactNode,
} from "react"
import ReactMarkdown from "react-markdown"
import { oneDark } from "react-syntax-highlighter/dist/esm/styles/prism"
import rehypeKatex from "rehype-katex"
import remarkGfm from "remark-gfm"
import remarkMath from "remark-math"
import { MermaidDiagram } from "../mermaid-diagram"
import {
  parseStructuredData,
  StructuredDataTable,
  type StructuredDataFormat,
} from "../structured-data-table"
import { safeMarkdownUrl } from "./helpers"

const SyntaxHighlighter = lazy(() =>
  import("react-syntax-highlighter").then(({ Prism }) => ({
    default: Prism,
  })),
)

function renderCitationChildren(
  children: ReactNode,
  sourceCount: number,
): ReactNode {
  return Children.toArray(children).flatMap<ReactNode>(
    (child, childIndex): ReactNode | ReactNode[] => {
      if (typeof child !== "string") {
        return [child]
      }

      return child
        .split(/(\[(?:来源\s*)?\d+\])/g)
        .map((part, partIndex) => {
          const match = part.match(
            /^\[(?:来源\s*)?(\d+)\]$/,
          )

          if (!match) {
            return part
          }

          const sourceNumber = match[1]

          if (
            sourceCount === 0 ||
            Number(sourceNumber) > sourceCount
          ) {
            return part
          }

          return (
            <a
              className="citation-badge"
              href={`#evidence-source-${sourceNumber}`}
              key={`${childIndex}-${partIndex}`}
              title={`查看来源 ${sourceNumber}`}
            >
              [{sourceNumber}]
            </a>
          )
        })
    },
  )
}

export const AssistantCodeBlock = memo(function AssistantCodeBlock({
  code,
  language,
}: {
  code: string
  language: string
}) {
  const [copied, setCopied] = useState(false)
  const [collapsed, setCollapsed] = useState(false)

  async function copyCode() {
    if (!code) {
      return
    }

    try {
      await navigator.clipboard.writeText(code)
      setCopied(true)
      window.setTimeout(() => setCopied(false), 1400)
    } catch {
      setCopied(false)
    }
  }

  return (
    <div className="assistant-code-shell">
      <div className="assistant-code-toolbar">
        <span>{language || "text"}</span>
        <div className="assistant-code-actions">
          <button
            className="assistant-code-copy"
            type="button"
            title={copied ? "已复制" : "复制代码"}
            aria-label={copied ? "已复制" : "复制代码"}
            onClick={() => void copyCode()}
          >
            {copied ? <Check size={14} /> : <Copy size={14} />}
          </button>
          <button
            className="assistant-code-copy"
            type="button"
            title={collapsed ? "展开代码" : "收起代码"}
            aria-label={collapsed ? "展开代码" : "收起代码"}
            aria-expanded={!collapsed}
            onClick={() => setCollapsed((value) => !value)}
          >
            {collapsed ? <ChevronRight size={15} /> : <ChevronDown size={15} />}
          </button>
        </div>
      </div>
      {!collapsed && (
        <Suspense
          fallback={
            <pre className="assistant-code-loading">
              <code>{code}</code>
            </pre>
          }
        >
          <SyntaxHighlighter
            language={language || "text"}
            style={oneDark}
            customStyle={{
              margin: 0,
              padding: "12px 15px",
              background: "#282c34",
              fontFamily: "var(--font-mono), ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace",
              fontSize: "13px",
              lineHeight: 1.55,
              whiteSpace: "pre-wrap",
              wordBreak: "normal",
              overflowWrap: "anywhere",
            }}
            codeTagProps={{
              style: {
                whiteSpace: "pre-wrap",
                wordBreak: "normal",
                overflowWrap: "anywhere",
              },
            }}
            showLineNumbers={false}
            wrapLongLines={false}
            PreTag="pre"
          >
            {code}
          </SyntaxHighlighter>
        </Suspense>
      )}
    </div>
  )
})

export const AssistantMarkdown = memo(function AssistantMarkdown({
  content,
  sourceCount,
}: {
  content: string
  sourceCount: number
}) {
  return (
    <div className="assistant-markdown">
      <ReactMarkdown
        remarkPlugins={[remarkGfm, remarkMath]}
        rehypePlugins={[[rehypeKatex, { throwOnError: false, strict: "ignore" }]]}
        urlTransform={safeMarkdownUrl}
        components={{
          a: ({ children, ...props }) => (
            <a
              {...props}
              target="_blank"
              rel="noreferrer"
            >
              {children}
            </a>
          ),
          code: ({
            className,
            children,
            ...props
          }) => {
            const codeText = String(children)
            const isBlock =
              Boolean(className) ||
              codeText.includes("\n")

            return (
              <code
                {...props}
                className={
                  isBlock
                    ? className
                    : "assistant-inline-code"
                }
              >
                {children}
              </code>
            )
          },
          pre: ({ children }) => {
            const codeElement = Children.toArray(children)[0]
            let code = ""
            let language = "text"

            if (isValidElement<{
              className?: string
              children?: ReactNode
            }>(codeElement)) {
              code = String(codeElement.props.children ?? "")
              const languages = codeElement.props.className?.split(/\s+/) ?? []
              language = languages
                .find((value) => value.startsWith("language-"))
                ?.slice("language-".length)
                .toLowerCase() || "text"

              if (languages.includes("language-mermaid")) {
                return <MermaidDiagram code={code} />
              }

              const format = languages
                .find((language) => language === "language-json" || language === "language-csv")
                ?.slice("language-".length) as StructuredDataFormat | undefined

              if (format) {
                const dataset = parseStructuredData(format, code)
                if (dataset) {
                  return <StructuredDataTable dataset={dataset} />
                }
              }
            }

            return (
              <AssistantCodeBlock code={code} language={language} />
            )
          },
          p: ({ children, ...props }) => (
            <p {...props}>
              {renderCitationChildren(
                children,
                sourceCount,
              )}
            </p>
          ),
          li: ({ children, ...props }) => (
            <li {...props}>
              {renderCitationChildren(
                children,
                sourceCount,
              )}
            </li>
          ),
        }}
      >
        {content}
      </ReactMarkdown>
    </div>
  )
})
