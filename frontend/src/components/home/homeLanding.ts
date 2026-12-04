import { iconData } from '@/components/common/modelIconData'

/* ---------- 首屏终端里的接入示例 ---------- */

export type CodeTone = 'dim' | 'str' | 'key' | 'prompt'
export interface CodeSegment { text: string; tone?: CodeTone }
export interface CodeLine { segments: CodeSegment[]; highlight?: boolean; cursor?: boolean }
export interface CodeSample { id: 'claude' | 'codex' | 'python'; name: string; lines: CodeLine[] }

const seg = (text: string, tone?: CodeTone): CodeSegment => ({ text, tone })
const prompt = seg('$ ', 'prompt')

/** 接口根地址：优先后台配置的 API 地址（只取 origin，避免重复 /v1），否则用当前站点。 */
export function resolveApiOrigin(configured: string, fallbackOrigin: string): string {
  const value = configured.trim()
  if (value) {
    try { return new URL(value).origin } catch { /* 非法地址时回退 */ }
  }
  return fallbackOrigin
}

/** Codex 自定义 provider 的 id：站点名只保留小写字母数字，例如 zz.naoy → zznaoy。 */
export function providerIdFromSiteName(siteName: string): string {
  return siteName.toLowerCase().replace(/[^a-z0-9]/g, '').slice(0, 24) || 'relay'
}

export function buildCodeSamples(opts: {
  origin: string
  keySample: string
  providerId: string
  claudeComment: string
}): CodeSample[] {
  const { origin, keySample, providerId, claudeComment } = opts
  const v1 = `${origin}/v1`
  const envKey = `${providerId.toUpperCase()}_API_KEY`
  return [
    {
      id: 'claude',
      name: 'Claude Code',
      lines: [
        { segments: [seg(`# ${claudeComment}`, 'dim')] },
        { segments: [prompt, seg('export ANTHROPIC_BASE_URL='), seg(`"${origin}"`, 'str')], highlight: true },
        { segments: [prompt, seg('export ANTHROPIC_AUTH_TOKEN='), seg(`"${keySample}"`, 'str')] },
        { segments: [] },
        { segments: [prompt, seg('claude')], cursor: true }
      ]
    },
    {
      id: 'codex',
      name: 'Codex',
      lines: [
        { segments: [seg('# ~/.codex/config.toml', 'dim')] },
        { segments: [seg('model_provider', 'key'), seg(' = '), seg(`"${providerId}"`, 'str')] },
        { segments: [seg('['), seg(`model_providers.${providerId}`, 'key'), seg(']')] },
        { segments: [seg('base_url', 'key'), seg(' = '), seg(`"${v1}"`, 'str')], highlight: true },
        { segments: [seg('wire_api', 'key'), seg(' = '), seg('"responses"', 'str')] },
        { segments: [seg('env_key', 'key'), seg(' = '), seg(`"${envKey}"`, 'str')] },
        { segments: [prompt, seg('codex')], cursor: true }
      ]
    },
    {
      id: 'python',
      name: 'Python',
      lines: [
        { segments: [seg('from', 'key'), seg(' openai '), seg('import', 'key'), seg(' OpenAI')] },
        { segments: [] },
        { segments: [seg('client = OpenAI(')] },
        { segments: [seg('    base_url='), seg(`"${v1}"`, 'str'), seg(',')], highlight: true },
        { segments: [seg('    api_key='), seg(`"${keySample}"`, 'str'), seg(',')] },
        { segments: [seg(')')] }
      ]
    }
  ]
}

/* ---------- 首屏底部的模型条（只展示海外模型） ---------- */

export interface HomeModel { icon: string; label: string; paths: string[]; brand: string | null }

const DARK_BRAND_COLORS = new Set(['#000000', '#16191E'])

export const HOME_MODELS: HomeModel[] = [
  ['claude', 'Claude'],
  ['openai', 'GPT'],
  ['gemini', 'Gemini'],
  ['xai', 'Grok']
].map(([icon, label]) => {
  const data = iconData[icon]
  return {
    icon,
    label,
    paths: data?.paths ?? [],
    // 黑色品牌色在深色主题下看不见，悬停时改用正文色
    brand: data && !DARK_BRAND_COLORS.has(data.color) ? data.color : null
  }
})

export function modelGlyph(icon: string | null): string[] {
  return icon ? iconData[icon]?.paths ?? [] : []
}

/* ---------- 第二屏线路图 ---------- */
// 画布 1000×640，HTML 卡片按百分比定位在同一坐标系上，整体随容器等比缩放。

export const FLOW_W = 1000
export const FLOW_H = 640
export const FLOW_HUB = { left: 460, right: 660, y: 320 }

export interface FlowTool { icon: string | null; name: string; path: string; y: number }

export const FLOW_TOOLS: FlowTool[] = [
  { icon: 'claude', name: 'Claude Code', path: '/v1/messages', y: 80 },
  { icon: 'openai', name: 'Codex', path: '/v1/responses', y: 240 },
  { icon: 'gemini', name: 'Gemini CLI', path: '/v1beta', y: 400 },
  { icon: null, name: 'OpenAI SDK', path: '/v1/chat/completions', y: 560 }
]

export const FLOW_UPSTREAM_YS = [150, 320, 490]

export const toolLinkPath = (y: number) =>
  `M250 ${y} C355 ${y} 355 ${FLOW_HUB.y} ${FLOW_HUB.left} ${FLOW_HUB.y}`

export const upstreamLinkPath = (y: number) =>
  `M${FLOW_HUB.right} ${FLOW_HUB.y} C725 ${FLOW_HUB.y} 725 ${y} 790 ${y}`

export const toPercentY = (y: number) => `${(y / FLOW_H) * 100}%`
