<template>
  <div
    id="dh-top"
    class="designed-home"
    :class="{ 'dh-dark': isDark }"
    :data-home-theme="isDark ? 'dark' : 'light'"
  >
    <a class="dh-skip" href="#dh-main">{{ t('home.designed.skip') }}</a>

    <!-- 导航 -->
    <header class="dh-bar">
      <div class="dh-wrap dh-bar-inner">
        <a class="dh-brand" href="#dh-top" :title="siteName">
          <span class="dh-mark" :class="{ 'dh-mark-crop': cropLogo }"><img :src="logo" alt="" width="32" height="32" /></span>
          <span class="dh-brand-name">{{ siteName }}</span>
        </a>
        <nav class="dh-nav" :aria-label="t('home.designed.navigation')">
          <a v-if="docUrl" :href="docUrl" target="_blank" rel="noopener noreferrer" data-testid="home-header-docs">{{ t('home.docs') }}</a>
          <RouterLink v-if="showModelPlazaEntry" to="/model-plaza">{{ t('home.designed.modelPlaza') }}</RouterLink>
          <RouterLink to="/key-usage">{{ t('home.designed.usage') }}</RouterLink>
        </nav>
        <div class="dh-bar-end">
          <div class="dh-locale"><slot name="locale" /></div>
          <button
            type="button"
            class="dh-icon-btn"
            data-testid="home-theme-toggle"
            :title="themeLabel"
            :aria-label="themeLabel"
            @click="emit('toggleTheme')"
          >
            <Icon :name="isDark ? 'sun' : 'moon'" size="md" />
          </button>
          <RouterLink
            :to="headerLoginTarget"
            class="dh-bar-link"
            :class="{ 'dh-account-primary': !showRegister }"
            data-testid="home-header-login"
          >{{ isAuthenticated ? t('home.goToDashboard') : t('home.login') }}</RouterLink>
          <RouterLink v-if="showRegister" to="/register" class="dh-bar-link dh-account-primary" data-testid="home-header-register">
            {{ t('home.designed.register') }}
          </RouterLink>
        </div>
      </div>
    </header>

    <main id="dh-main" tabindex="-1">
      <!-- 首屏 -->
      <section class="dh-hero" aria-labelledby="dh-title">
        <div class="dh-wrap dh-hero-inner">
          <div class="dh-hero-grid">
            <div>
              <h1 id="dh-title" class="dh-rise" style="--i: 1">
                <span>{{ t('home.designed.titleLead') }}</span><em>{{ t('home.designed.titleAccent') }}</em>
              </h1>
              <p v-if="customSubtitle" class="dh-lead dh-lead-custom dh-rise" style="--i: 2">{{ customSubtitle }}</p>
              <p v-else class="dh-lead dh-rise" style="--i: 2">
                <span>{{ t('home.designed.descriptionLine1') }}</span>
                <span>{{ t('home.designed.descriptionLine2Before') }}<code>base_url</code>{{ t('home.designed.descriptionLine2After') }}</span>
              </p>
              <div class="dh-actions dh-rise" style="--i: 3">
                <RouterLink class="dh-btn dh-btn-solid dh-btn-lg" :to="primaryTarget" data-testid="home-primary-action">
                  {{ primaryLabel }}
                  <Icon name="arrowRight" size="sm" />
                </RouterLink>
                <a
                  v-if="docUrl"
                  class="dh-btn dh-btn-line dh-btn-lg"
                  :href="docUrl"
                  target="_blank"
                  rel="noopener noreferrer"
                  data-testid="home-docs-action"
                >{{ t('home.designed.viewDocs') }}</a>
                <RouterLink
                  v-else-if="showRegister"
                  class="dh-btn dh-btn-line dh-btn-lg"
                  to="/login"
                  data-testid="home-signin-action"
                >{{ t('home.designed.signIn') }}</RouterLink>
              </div>
            </div>

            <div class="dh-rise" style="--i: 3">
              <div class="dh-term" data-testid="home-terminal" @mouseenter="pauseRotation" @mouseleave="resumeRotation">
                <div class="dh-term-head">
                  <div class="dh-term-dots" aria-hidden="true"><i></i><i></i><i></i></div>
                  <div class="dh-tabs" role="tablist" :aria-label="t('home.designed.terminalLabel')">
                    <button
                      v-for="(sample, i) in samples"
                      :key="sample.id"
                      type="button"
                      role="tab"
                      class="dh-tab"
                      :aria-selected="i === sampleIndex"
                      @click="pickSample(i)"
                    >{{ sample.name }}</button>
                  </div>
                  <span class="dh-term-host">{{ apiHost }}</span>
                </div>
                <div :key="currentSample.id" class="dh-term-body" role="tabpanel">
                  <div
                    v-for="(line, n) in currentSample.lines"
                    :key="n"
                    class="dh-ln"
                    :class="{ 'dh-ln-hl': line.highlight }"
                    :style="{ animationDelay: `${n * 70}ms` }"
                  >
                    <span class="dh-code"><span
                      v-for="(part, j) in line.segments"
                      :key="j"
                      :class="part.tone ? `dh-c-${part.tone}` : undefined"
                    >{{ part.text }}</span><span v-if="line.cursor" class="dh-cursor"></span></span>
                    <span v-if="line.highlight" class="dh-ln-tag">{{ t('home.designed.onlyChange') }}</span>
                  </div>
                </div>
              </div>
            </div>
          </div>

          <div class="dh-models dh-rise" style="--i: 5">
            <div class="dh-models-group">
              <span class="dh-models-label">{{ t('home.designed.modelsLabel') }}</span>
              <ul>
                <li v-for="model in HOME_MODELS" :key="model.icon" :data-model="model.icon" :style="model.brand ? { '--dh-brand': model.brand } : undefined">
                  <svg viewBox="0 0 24 24" fill-rule="evenodd" aria-hidden="true"><path v-for="(p, j) in model.paths" :key="j" :d="p" /></svg>
                  {{ model.label }}
                </li>
              </ul>
            </div>
            <div class="dh-models-group dh-clients">
              <span class="dh-models-label">{{ t('home.designed.clientsLabel') }}</span>
              <ul>
                <li v-for="client in clients" :key="client" data-client>{{ client }}</li>
              </ul>
            </div>
          </div>
        </div>
      </section>

      <!-- 第二屏：工作方式 -->
      <section ref="howSection" class="dh-how" :class="{ 'dh-in': howInView }" aria-labelledby="dh-how-title">
        <div class="dh-wrap dh-how-grid">
          <div class="dh-reveal">
            <h2 id="dh-how-title"><span>{{ t('home.designed.how.titleLead') }}</span><em>{{ t('home.designed.how.titleAccent') }}</em></h2>
            <p class="dh-how-lead">{{ t('home.designed.how.lead') }}</p>
            <ul class="dh-checks">
              <li>{{ t('home.designed.how.point1') }}</li>
              <li>{{ t('home.designed.how.point2') }}</li>
              <li>{{ t('home.designed.how.point3') }}</li>
            </ul>
          </div>

          <div class="dh-flow dh-reveal" role="img" :aria-label="t('home.designed.how.diagramLabel')" data-testid="home-flow">
            <svg :viewBox="`0 0 ${FLOW_W} ${FLOW_H}`" preserveAspectRatio="none" aria-hidden="true">
              <path v-for="(tool, i) in FLOW_TOOLS" :key="tool.name" :ref="el => setToolPath(el, i)" class="dh-f-line" :d="toolLinkPath(tool.y)" />
              <path
                v-for="(y, i) in FLOW_UPSTREAM_YS"
                :key="y"
                :ref="el => setUpstreamPath(el, i)"
                class="dh-f-line dh-f-route"
                :class="{ 'dh-on': i === activeRoute }"
                :d="upstreamLinkPath(y)"
              />
              <g ref="dotsLayer"></g>
            </svg>
            <div v-for="tool in FLOW_TOOLS" :key="tool.name" class="dh-f-card dh-f-tool" :style="{ top: toPercentY(tool.y) }">
              <svg v-if="tool.icon" viewBox="0 0 24 24" fill-rule="evenodd" aria-hidden="true"><path v-for="(p, j) in modelGlyph(tool.icon)" :key="j" :d="p" /></svg>
              <svg v-else class="dh-f-sdk" viewBox="0 0 24 24" aria-hidden="true"><path d="m8 7-5 5 5 5M16 7l5 5-5 5" /></svg>
              <span><span class="dh-f-name">{{ tool.name }}</span><span class="dh-f-sub">{{ tool.path }}</span></span>
            </div>
            <div class="dh-f-hub">
              <span class="dh-mark dh-f-owl" :class="{ 'dh-mark-crop': cropLogo }"><img :src="logo" alt="" width="46" height="46" /></span>
              <strong>{{ siteName }}</strong>
              <span class="dh-f-hub-tag">{{ t('home.designed.how.hubTag') }}</span>
            </div>
            <div
              v-for="(y, i) in FLOW_UPSTREAM_YS"
              :key="y"
              class="dh-f-card dh-f-up"
              :class="{ 'dh-on': i === activeRoute, 'dh-limited': i === limitedRoute }"
              :style="{ top: toPercentY(y) }"
              data-testid="home-flow-upstream"
            >
              <i class="dh-f-st"></i>
              <span class="dh-f-name">{{ t('home.designed.how.upstream') }} {{ i + 1 }}</span>
              <span class="dh-f-tag">{{ upstreamStatus(i) }}</span>
            </div>
          </div>
        </div>
      </section>
    </main>

    <footer class="dh-footer"><div class="dh-wrap">© {{ currentYear }} {{ siteName }}</div></footer>
  </div>
</template>

<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import Icon from '@/components/icons/Icon.vue'
import {
  FLOW_H,
  FLOW_TOOLS,
  FLOW_UPSTREAM_YS,
  FLOW_W,
  HOME_MODELS,
  buildCodeSamples,
  modelGlyph,
  providerIdFromSiteName,
  resolveApiOrigin,
  toPercentY,
  toolLinkPath,
  upstreamLinkPath
} from './homeLanding'
import './designed-home.css'

const props = defineProps<{
  isDark: boolean
  siteName: string
  siteLogo: string
  siteSubtitle: string
  docUrl: string
  apiBaseUrl?: string
  isAuthenticated: boolean
  dashboardPath: string
  showModelPlazaEntry: boolean
  registrationEnabled: boolean
}>()
const emit = defineEmits<{ toggleTheme: [] }>()
const { t } = useI18n()

const KEY_SAMPLE = 'sk-••••••••7f3a'
const currentYear = new Date().getFullYear()
const logo = computed(() => props.siteLogo || '/logo.svg')
// 自定义 logo（当前是带文字的方图）放大裁出主体；默认 logo 原样显示
const cropLogo = computed(() => Boolean(props.siteLogo))
const themeLabel = computed(() => props.isDark ? t('home.switchToLight') : t('home.switchToDark'))

/* ---------- 账号入口 ---------- */
const showRegister = computed(() => !props.isAuthenticated && props.registrationEnabled)
const headerLoginTarget = computed(() => props.isAuthenticated ? props.dashboardPath : '/login')
const primaryTarget = computed(() => {
  if (props.isAuthenticated) return props.dashboardPath
  return props.registrationEnabled ? '/register' : '/login'
})
const primaryLabel = computed(() => {
  if (props.isAuthenticated) return t('home.goToDashboard')
  return props.registrationEnabled ? t('home.designed.register') : t('home.designed.signIn')
})

/** 后台配置了有意义的副标题就用它，否则用默认文案（副标题只是重复站点名时也视为没配）。 */
const customSubtitle = computed(() => {
  const subtitle = props.siteSubtitle.trim()
  return subtitle && subtitle.toLowerCase() !== props.siteName.trim().toLowerCase() ? subtitle : ''
})

/* ---------- 终端示例 ---------- */
const apiOrigin = computed(() => resolveApiOrigin(
  props.apiBaseUrl || '',
  typeof window !== 'undefined' ? window.location.origin : ''
))
const apiHost = computed(() => apiOrigin.value.replace(/^https?:\/\//, ''))
const samples = computed(() => buildCodeSamples({
  origin: apiOrigin.value,
  keySample: KEY_SAMPLE,
  providerId: providerIdFromSiteName(props.siteName),
  claudeComment: t('home.designed.claudeComment')
}))
const sampleIndex = ref(0)
const currentSample = computed(() => samples.value[sampleIndex.value])
const clients = computed(() => ['Claude Code', 'Codex', 'Gemini CLI', t('home.designed.openaiCompatible')])

const prefersReducedMotion = () =>
  typeof window !== 'undefined' && typeof window.matchMedia === 'function' &&
  window.matchMedia('(prefers-reduced-motion: reduce)').matches

let rotationTimer: ReturnType<typeof setTimeout> | undefined
let userPickedSample = false
function scheduleRotation() {
  clearTimeout(rotationTimer)
  if (userPickedSample || prefersReducedMotion()) return
  rotationTimer = setTimeout(() => {
    sampleIndex.value = (sampleIndex.value + 1) % samples.value.length
    scheduleRotation()
  }, 7000)
}
function pickSample(i: number) {
  userPickedSample = true
  clearTimeout(rotationTimer)
  sampleIndex.value = i
}
const pauseRotation = () => clearTimeout(rotationTimer)
const resumeRotation = () => scheduleRotation()

/* ---------- 第二屏线路图 ---------- */
const activeRoute = ref(0)
const limitedRoute = ref(-1)
function upstreamStatus(i: number) {
  if (i === activeRoute.value) return t('home.designed.how.active')
  if (i === limitedRoute.value) return t('home.designed.how.limited')
  return t('home.designed.how.standby')
}

const howSection = ref<HTMLElement | null>(null)
const howInView = ref(false)
const dotsLayer = ref<SVGGElement | null>(null)
const toolPaths: SVGPathElement[] = []
const upstreamPaths: SVGPathElement[] = []
const setToolPath = (el: unknown, i: number) => { if (el) toolPaths[i] = el as SVGPathElement }
const setUpstreamPath = (el: unknown, i: number) => { if (el) upstreamPaths[i] = el as SVGPathElement }

let flowVisible = false
let failoverTimer: ReturnType<typeof setInterval> | undefined
let recoverTimer: ReturnType<typeof setTimeout> | undefined
let frame = 0
let observer: IntersectionObserver | undefined

interface FlowDot { el: SVGCircleElement; path: SVGPathElement; start: number; duration: number; leg: 0 | 1 }
const dots: FlowDot[] = []

function startFlowAnimation() {
  // 每隔几秒：当前线路被限流 → 流量转到下一条 → 被限流的线路稍后恢复待命
  failoverTimer = setInterval(() => {
    limitedRoute.value = activeRoute.value
    activeRoute.value = (activeRoute.value + 1) % FLOW_UPSTREAM_YS.length
    clearTimeout(recoverTimer)
    recoverTimer = setTimeout(() => { limitedRoute.value = -1 }, 2600)
  }, 5200)

  let lastSpawn = 0
  const tick = (now: number) => {
    const layer = dotsLayer.value
    if (layer && flowVisible && toolPaths.length && now - lastSpawn > 520) {
      lastSpawn = now
      const el = document.createElementNS('http://www.w3.org/2000/svg', 'circle')
      el.setAttribute('r', '4.5')
      el.setAttribute('class', 'dh-f-dot')
      layer.appendChild(el)
      dots.push({ el, path: toolPaths[Math.floor(Math.random() * toolPaths.length)], start: now, duration: 1100, leg: 0 })
    }
    for (let i = dots.length - 1; i >= 0; i--) {
      const dot = dots[i]
      const k = Math.min(1, Math.max(0, (now - dot.start) / dot.duration))
      const eased = k < 0.5 ? 2 * k * k : 1 - Math.pow(-2 * k + 2, 2) / 2
      const point = dot.path.getPointAtLength(dot.path.getTotalLength() * eased)
      dot.el.setAttribute('cx', String(point.x))
      dot.el.setAttribute('cy', String(point.y))
      if (k < 1) continue
      if (dot.leg === 0 && upstreamPaths[activeRoute.value]) {
        Object.assign(dot, { leg: 1, path: upstreamPaths[activeRoute.value], start: now + 120, duration: 800 })
      } else {
        dot.el.remove()
        dots.splice(i, 1)
      }
    }
    frame = requestAnimationFrame(tick)
  }
  frame = requestAnimationFrame(tick)
}

onMounted(() => {
  scheduleRotation()
  const reduced = prefersReducedMotion()
  if (reduced) {
    // 不播放动画时直接展示「线路 1 限流、线路 2 接手」这一刻
    activeRoute.value = 1
    limitedRoute.value = 0
  }
  if (typeof IntersectionObserver === 'undefined' || !howSection.value) {
    howInView.value = true
  } else {
    observer = new IntersectionObserver(([entry]) => {
      flowVisible = entry.isIntersecting
      if (entry.isIntersecting) howInView.value = true
    }, { threshold: 0.2 })
    observer.observe(howSection.value)
  }
  if (!reduced && typeof requestAnimationFrame === 'function') startFlowAnimation()
})

onBeforeUnmount(() => {
  clearTimeout(rotationTimer)
  clearInterval(failoverTimer)
  clearTimeout(recoverTimer)
  cancelAnimationFrame(frame)
  observer?.disconnect()
  dots.splice(0).forEach(dot => dot.el.remove())
})
</script>
