/**
 * 高峰时段倍率的共享展示逻辑。
 *
 * 高峰时段由后端判定（Group.IsPeakAt）：
 *   - custom：按服务器全局时区判定 [peak_start, peak_end)，前端展示必须带上服务器时区标注
 *     （来自公共设置 server_utc_offset），避免用户按浏览器本地时间误读计费窗口；
 *   - deepseek_official：跟随 DeepSeek 官方峰谷时段（工作日北京时间 09-12、14-18，周末全天低谷），
 *     时段固定为北京时间，展示文案自带说明，不再拼服务器时区。
 *
 * peak_rate_multiplier 是高峰时段的实际倍率（绝对值，如平时 0.06、高峰 0.12），不是叠加因子。
 */

/** 调用方传入的翻译函数（组件内 useI18n().t）；工具模块不直接依赖全局 i18n 实例，便于单测 mock。 */
export type PeakTranslate = (key: string) => string

const DEEPSEEK_OFFICIAL_FALLBACK = 'DeepSeek official peak hours'

export const PEAK_SCHEDULE_CUSTOM = 'custom'
export const PEAK_SCHEDULE_DEEPSEEK_OFFICIAL = 'deepseek_official'
export type PeakSchedule = typeof PEAK_SCHEDULE_CUSTOM | typeof PEAK_SCHEDULE_DEEPSEEK_OFFICIAL

export interface PeakRateFields {
  peak_rate_enabled?: boolean
  peak_schedule?: string
  peak_start?: string
  peak_end?: string
  peak_rate_multiplier?: number
}

export function isDeepSeekOfficialPeakSchedule(fields?: PeakRateFields | null): boolean {
  return fields?.peak_schedule === PEAK_SCHEDULE_DEEPSEEK_OFFICIAL
}

export function hasPeakRate(fields?: PeakRateFields | null): boolean {
  if (!fields?.peak_rate_enabled) return false
  if (isDeepSeekOfficialPeakSchedule(fields)) return true
  return Boolean(fields.peak_start && fields.peak_end)
}

/** "+08:00" → "UTC+08:00"；旧缓存无该字段时返回空串，调用方降级为不带时区标注 */
export function serverTimezoneLabel(utcOffset?: string | null): string {
  return utcOffset ? `UTC${utcOffset}` : ''
}

/**
 * 仅时段部分：custom 为 "14:00-18:00 (UTC+08:00)"（tzLabel 为空时省略括号）；
 * deepseek_official 为本地化的官方时段说明。
 */
export function formatPeakWindow(
  fields: PeakRateFields | null | undefined,
  tzLabel?: string,
  translate?: PeakTranslate
): string {
  if (!hasPeakRate(fields) || !fields) return ''
  if (isDeepSeekOfficialPeakSchedule(fields)) {
    return translate ? translate('common.peakScheduleDeepSeekOfficial') : DEEPSEEK_OFFICIAL_FALLBACK
  }
  const base = `${fields.peak_start}-${fields.peak_end}`
  return tzLabel ? `${base} (${tzLabel})` : base
}

/** 时段 + 高峰实际倍率，如 "14:00-18:00 (UTC+08:00) 0.12x" */
export function formatPeakRateWindow(
  fields: PeakRateFields | null | undefined,
  tzLabel?: string,
  translate?: PeakTranslate
): string {
  const window = formatPeakWindow(fields, tzLabel, translate)
  if (!window || !fields) return ''
  return `${window} ${fields.peak_rate_multiplier ?? 1}x`
}

/**
 * 与后端 isDeepSeekOfficialPeakAt 一致：01:00–04:00 与 06:00–10:00 UTC（半开区间），
 * 仅工作日；北京时间（固定 +8）周六/周日全天低谷。
 */
export function isDeepSeekOfficialPeakAt(timestamp: number): boolean {
  const beijingDay = new Date(timestamp + 8 * 3600 * 1000).getUTCDay()
  if (beijingDay === 0 || beijingDay === 6) return false
  const hour = new Date(timestamp).getUTCHours()
  return (hour >= 1 && hour < 4) || (hour >= 6 && hour < 10)
}
