/**
 * 图表统一配色：以石板蓝、琥珀为主色（与首页和内页主题一致），其余为压低饱和度的辅助色，
 * 让饼图、折线图在暖白/暖黑底上不抢眼。顺序即分配顺序，最重要的数据先拿到主色。
 */
export const CHART_PALETTE: readonly string[] = [
  '#41638a', // 石板蓝
  '#c58b2b', // 琥珀
  '#6f9a80', // 鼠尾草绿
  '#8fb0cf', // 雾蓝
  '#b8665a', // 赭红
  '#8a7aa0', // 灰紫
  '#5f8f93', // 青灰
  '#d4b483', // 沙色
  '#2e4a6b', // 深石板蓝
  '#a39e93', // 暖灰
  '#9aa35f', // 橄榄
  '#c4939a' // 灰玫
]

/** 坐标轴文字与网格线：暖灰，深浅色各一套。 */
export function chartAxisColors(dark: boolean) {
  return {
    text: dark ? '#bcb6ac' : '#5a5c61',
    grid: dark ? '#2a2926' : '#e2ded5'
  }
}
