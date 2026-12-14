import {
  BarChart3,
  BookOpen,
  Code2,
  Compass,
  FolderOpen,
  LayoutDashboard,
  Search,
  Sparkles,
  Zap,
} from "lucide-react"
import type { DiscoverPrompt, NavigationItem } from "./types"

export const finalResponseNodes = new Set([
  "direct_answer",
  "writer",
  "deep_writer",
  "finalize",
])

export const navigationItems: NavigationItem[] = [
  {
    key: "Dashboard",
    label: "工作台",
    icon: LayoutDashboard,
  },
  {
    key: "Discover",
    label: "发现",
    icon: Compass,
  },
  {
    key: "Library",
    label: "资料库",
    icon: FolderOpen,
  },
  {
    key: "Triggers",
    label: "自动化",
    icon: Zap,
  },
]

export const discoverPrompts: DiscoverPrompt[] = [
  {
    title: "技术与市场趋势调研",
    description:
      "梳理新兴技术市场的驱动因素、主要参与者与发展方向。",
    category: "Research",
    prompt:
      "请调研【技术或行业】的当前市场趋势，比较主要企业、近期进展、推广障碍及未来三年可能的变化。引用可靠来源，并区分已证实的事实与预测。",
    icon: BarChart3,
  },
  {
    title: "学术研究进展",
    description:
      "查找并比较近期论文、研究方法、主要发现与待解决问题。",
    category: "Academic",
    prompt:
      "请综述【主题】的近期学术研究，列出有影响力及最新的论文，比较研究方法与结论，指出局限并总结尚未解决的问题。请提供引用来源和发表日期。",
    icon: BookOpen,
  },
  {
    title: "智能体框架比较",
    description:
      "从架构、工具调用、记忆机制和生产适用性比较主流智能体框架。",
    category: "Research",
    prompt:
      "请比较适用于生产应用的主流智能体框架，从架构、工具调用、记忆、编排、可观测性、优势与局限等方面进行评估，并使用最新文档和可靠来源支持结论。",
    icon: Compass,
  },
  {
    title: "Python 数据可视化",
    description:
      "根据数据集制作清晰的图表，并说明实现方法与数据假设。",
    category: "Coding",
    prompt:
      "请编写 Python 脚本，读取【数据来源】并清理相关字段，围绕【问题或指标】生成清晰的可视化图表。说明运行方法，并指出数据处理中的假设。",
    icon: Code2,
  },
  {
    title: "论文解读与总结",
    description:
      "提炼论文的研究问题、方法、证据、贡献与局限。",
    category: "Academic",
    prompt:
      "请解读论文【标题或链接】，说明其研究问题、核心方法、主要结果、贡献、假设与局限，并区分作者的主张和你的分析。",
    icon: Search,
  },
  {
    title: "创意写作大纲",
    description:
      "将故事设定整理为包含人物动机和关键情节的结构化大纲。",
    category: "Writing",
    prompt:
      "请根据以下设定创作故事大纲：【故事设定】。提出核心冲突、人物动机、关键转折和结局，确保情节连贯，并避免陈词滥调。",
    icon: Sparkles,
  },
]

export const discoverCategories = [
  "All",
  "Research",
  "Academic",
  "Writing",
  "Coding",
] as const

export const discoverCategoryLabels: Record<
  (typeof discoverCategories)[number],
  string
> = {
  All: "全部",
  Research: "研究",
  Academic: "学术",
  Writing: "写作",
  Coding: "编程",
}

export const fallbackModelOptions = [
  "deepseek-chat",
  "deepseek-reasoner",
]

export const selectedModelStorageKey = "puzzleresearch-selected-model"

export const suggestions = [
  {
    label: "调研智能体领域的最新进展",
    prompt:
      "请梳理人工智能智能体领域的最新研究与应用进展，比较主流框架的架构、工具调用和记忆机制，并引用可靠来源。",
    icon: BarChart3,
  },
  {
    label: "比较不同技术方案",
    prompt:
      "请比较以下方案：【方案 A】与【方案 B】。从原理、性能、成本、适用场景和局限进行分析，并说明判断依据。",
    icon: Code2,
  },
  {
    label: "解读一篇研究论文",
    prompt:
      "请解读这篇论文：【论文标题或链接】。概括研究问题、方法、主要发现、贡献与局限，并区分作者结论和你的分析。",
    icon: BookOpen,
  },
  {
    label: "撰写结构化研究报告",
    prompt:
      "请围绕【研究主题】撰写结构化研究报告，包含背景、核心问题、证据与来源、分析、结论及仍待验证的问题。",
    icon: Sparkles,
  },
]
