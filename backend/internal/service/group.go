package service

import (
	"errors"
	"fmt"
	"math"
	"strings"
	"time"

	"github.com/Wei-Shaw/sub2api/internal/domain"
	"github.com/Wei-Shaw/sub2api/internal/pkg/timezone"
)

type OpenAIMessagesDispatchModelConfig = domain.OpenAIMessagesDispatchModelConfig
type GroupCodexModelsManifestConfig = domain.GroupCodexModelsManifestConfig
type ReasoningEffortMapping = domain.ReasoningEffortMapping

type Group struct {
	ID             int64
	Name           string
	Description    string
	I18n           GroupI18n // 名称与描述的界面语言译文；缺失的语言沿用 Name/Description
	Platform       string
	RateMultiplier float64
	// 高峰时段倍率：peak_rate_enabled 为 true 且处于高峰时段（PeakSchedule 决定判定方式）时，
	// token 计费倍率改用 PeakRateMultiplier。注意 PeakRateMultiplier 是高峰时段的实际倍率
	// （绝对值，如平时 0.06、高峰 0.12），不是叠加在 RateMultiplier 上的因子（migration 254 起）。
	// 详见 IsPeakAt / TokenRatesAt。
	PeakRateEnabled    bool
	PeakSchedule       string // custom | deepseek_official，见 PeakSchedule* 常量
	PeakStart          string
	PeakEnd            string
	PeakRateMultiplier float64
	IsExclusive        bool
	Status             string
	Hydrated           bool // indicates the group was loaded from a trusted repository source
	// DuplicateOperationID is internal persistence metadata used only to recover
	// an already committed one-click copy. It must never be mapped to API DTOs.
	DuplicateOperationID string

	SubscriptionType    string
	DailyLimitUSD       *float64
	WeeklyLimitUSD      *float64
	MonthlyLimitUSD     *float64
	DefaultValidityDays int

	// 图片生成计费配置（antigravity 和 gemini 平台使用）
	AllowImageGeneration         bool
	AllowBatchImageGeneration    bool
	ImageCountBilling            bool
	ImageRateIndependent         bool
	ImageRateMultiplier          float64
	ImagePrice1K                 *float64
	ImagePrice2K                 *float64
	ImagePrice4K                 *float64
	ImagePrice8K                 *float64
	BatchImageDiscountMultiplier float64
	BatchImageHoldMultiplier     float64
	VideoRateIndependent         bool
	VideoRateMultiplier          float64
	VideoPrice480P               *float64
	VideoPrice720P               *float64
	VideoPrice1080P              *float64
	// VideoModelPrices is optional per-model-family per-second pricing
	// (groups.video_model_prices JSONB). Shape: family → resolution → USD/s.
	// When set for a model, overrides VideoPrice* for that model only.
	VideoModelPrices map[string]map[string]float64
	// Codex alpha/search 网页搜索单次价格（USD/次，仅 openai 平台使用）；
	// nil 表示使用默认价 defaultWebSearchPricePerCall（官方 $10/1000 次）。
	WebSearchPricePerCall *float64

	// 搜索工具显式定价（per 1k calls）。
	SearchPricePer1k *float64
	// Grok Voice 显式定价（分组级，不按文本 RateMultiplier）。
	AudioRealtimePricePerMin     *float64
	AudioTTSPricePerMillionChars *float64
	AudioSTTPricePerHour         *float64

	// ModelPricing overrides channel and built-in prices for matching models.
	// Token intervals are selected only when LongContextPricingEnabled is true.
	LongContextPricingEnabled bool
	ModelPricing              []ChannelModelPricing

	// Claude Code 客户端限制
	ClaudeCodeOnly  bool
	FallbackGroupID *int64
	// 无效请求兜底分组（仅 anthropic 平台使用）
	FallbackGroupIDOnInvalidRequest *int64

	// Model routing configuration.
	ModelRouting        map[string][]int64
	ModelRoutingEnabled bool

	MCPXMLInject         bool
	SupportedModelScopes []string

	SortOrder int

	// OpenAI Messages 调度配置（仅 openai 平台使用）
	AllowMessagesDispatch       bool
	AllowLive                   bool
	ForceOpenAIFast             bool // 强制 OpenAI 网关请求使用 service_tier=priority
	ForceOpenAIUltrafast        bool // 对支持 Ultrafast 的模型强制 service_tier=ultrafast，优先于 ForceOpenAIFast
	FreeOpenAIFast              bool // OpenAI Fast 请求按 Standard 价格向用户计费
	RequireOAuthOnly            bool // 仅允许非 apikey 类型账号关联（OpenAI/Antigravity/Anthropic/Gemini）
	RequirePrivacySet           bool // 调度时仅允许 privacy 已成功设置的账号（OpenAI/Antigravity/Anthropic/Gemini）
	DefaultMappedModel          string
	MessagesDispatchModelConfig OpenAIMessagesDispatchModelConfig
	ModelAllowlist              GroupModelAllowlist
	// CodexModelsManifestConfig 开启后，普通模型列表与 Codex manifest 优先使用
	// 固定账号列表拉取并合并，不经过调度器（仅 openai 平台）。
	CodexModelsManifestConfig GroupCodexModelsManifestConfig

	// RPMLimit 分组级每分钟请求数上限（0 = 不限制）。
	// 一旦设置即接管该分组用户的限流（覆盖用户级 rpm_limit），可被 user-group rpm_override 进一步覆盖。
	RPMLimit int

	// MaxReasoningEffort limits the effective Anthropic/OpenAI reasoning effort.
	// Empty means unlimited; supported values are minimal/low/medium/high/xhigh/max.
	MaxReasoningEffort string
	// MaxReasoningEffortOverLimit is the access control when an explicit effort
	// exceeds the ceiling: downgrade (default) or deny.
	MaxReasoningEffortOverLimit string
	// ReasoningEffortMappings rewrites explicit request values before applying the ceiling.
	ReasoningEffortMappings []ReasoningEffortMapping

	// 分组利润控制（五个 token 计费平台可启用）。
	// 调度准入条件：账号倍率 U 满足 U <= D*(1-margin-buffer)，
	// D 为请求用户当刻有效下游倍率（用户覆盖 ?? 分组默认，再乘高峰因子）。
	// 只过滤候选账号，不改变既有排序/评分/粘性/熔断。
	ProfitControlEnabled bool
	ProfitMinMargin      float64 // 最低毛利率，小数存储（0.30=30%）
	ProfitSafetyBuffer   float64 // 安全缓冲，小数，与 margin 相加后从 D 中扣除

	CreatedAt time.Time
	UpdatedAt time.Time

	AccountGroups           []AccountGroup
	AccountCount            int64
	ActiveAccountCount      int64
	RateLimitedAccountCount int64
}

// IsGroupBindableInSimpleMode is the shared policy for groups that may be
// surfaced and bound to accounts while running in simple mode.
func IsGroupBindableInSimpleMode(group *Group) bool {
	return group != nil && group.Platform != PlatformComposite
}

func (g *Group) IsActive() bool {
	return g.Status == StatusActive
}

func (g *Group) IsSubscriptionType() bool {
	return g.SubscriptionType == SubscriptionTypeSubscription
}

func (g *Group) HasDailyLimit() bool {
	return g.DailyLimitUSD != nil && *g.DailyLimitUSD > 0
}

func (g *Group) HasWeeklyLimit() bool {
	return g.WeeklyLimitUSD != nil && *g.WeeklyLimitUSD > 0
}

func (g *Group) HasMonthlyLimit() bool {
	return g.MonthlyLimitUSD != nil && *g.MonthlyLimitUSD > 0
}

// GetImagePrice returns the configured image price for a given size.
func (g *Group) GetImagePrice(imageSize string) *float64 {
	switch imageSize {
	case "1K":
		return g.ImagePrice1K
	case "2K":
		return g.ImagePrice2K
	case "4K":
		return g.ImagePrice4K
	case "8K":
		return g.ImagePrice8K
	default:
		return g.ImagePrice2K
	}
}

// GetVideoPrice 根据 resolution 返回对应的视频生成价格。
// 如果分组未配置价格，返回 nil（调用方应使用默认值）。
func (g *Group) GetVideoPrice(resolution string) *float64 {
	switch NormalizeVideoBillingResolutionOrDefault(resolution) {
	case VideoBillingResolution480P:
		return g.VideoPrice480P
	case VideoBillingResolution720P:
		return g.VideoPrice720P
	case VideoBillingResolution1080P:
		return g.VideoPrice1080P
	default:
		return g.VideoPrice480P
	}
}

// GetVideoPriceForModel prefers VideoModelPrices for the model family, then flat columns.
func (g *Group) GetVideoPriceForModel(model, resolution string) *float64 {
	if g == nil {
		return nil
	}
	if price := LookupVideoModelPrice(g.VideoModelPrices, model, resolution); price != nil {
		return price
	}
	return g.GetVideoPrice(resolution)
}

// VideoPriceConfig builds billing config including optional per-model map.
func (g *Group) VideoPriceConfig() *VideoPriceConfig {
	if g == nil {
		return nil
	}
	return &VideoPriceConfig{
		Price480P:   g.VideoPrice480P,
		Price720P:   g.VideoPrice720P,
		Price1080P:  g.VideoPrice1080P,
		ModelPrices: NormalizeVideoModelPrices(g.VideoModelPrices),
	}
}

// IsGroupContextValid reports whether a group from context has the fields required for routing decisions.
func IsGroupContextValid(group *Group) bool {
	if group == nil {
		return false
	}
	if group.ID <= 0 {
		return false
	}
	if !group.Hydrated {
		return false
	}
	if group.Platform == "" || group.Status == "" {
		return false
	}
	return true
}

// GetRoutingAccountIDs returns the configured account ids for the requested model.
func (g *Group) GetRoutingAccountIDs(requestedModel string) []int64 {
	if !g.ModelRoutingEnabled || len(g.ModelRouting) == 0 || requestedModel == "" {
		return nil
	}

	if accountIDs, ok := g.ModelRouting[requestedModel]; ok && len(accountIDs) > 0 {
		return accountIDs
	}

	for pattern, accountIDs := range g.ModelRouting {
		if matchModelPattern(pattern, requestedModel) && len(accountIDs) > 0 {
			return accountIDs
		}
	}

	return nil
}

// matchModelPattern supports exact matches and suffix '*' prefix matching.
func matchModelPattern(pattern, model string) bool {
	if pattern == model {
		return true
	}

	if strings.HasSuffix(pattern, "*") {
		prefix := strings.TrimSuffix(pattern, "*")
		return strings.HasPrefix(model, prefix)
	}

	return false
}

// parseMinutes 把 "HH:MM" 解析为当日分钟数（0..1439），格式非法返回 (0,false)。
// 手工解析而非 time.Parse：本函数位于每请求的计费热路径（PeakMultiplierAt），
// 避免对静态配置字符串重复走 layout 解析与 time.Time 分配。
// 接受集与 time.Parse("15:04", s) 完全一致（存量数据按旧解析写入，不得收窄）：
// 小时 1–2 位数字（0..23，允许不补零如 "1:30"），分钟固定 2 位数字（00..59）。
func parseMinutes(hhmm string) (int, bool) {
	colon := strings.IndexByte(hhmm, ':')
	if (colon != 1 && colon != 2) || len(hhmm)-colon-1 != 2 {
		return 0, false
	}
	h := 0
	for i := 0; i < colon; i++ {
		d := hhmm[i] - '0'
		if d > 9 {
			return 0, false
		}
		h = h*10 + int(d)
	}
	m1, m2 := hhmm[colon+1]-'0', hhmm[colon+2]-'0'
	if m1 > 9 || m2 > 9 {
		return 0, false
	}
	m := int(m1)*10 + int(m2)
	if h > 23 || m > 59 {
		return 0, false
	}
	return h*60 + m, true
}

// 高峰时段方案（groups.peak_schedule）。
const (
	// PeakScheduleCustom 自定义单一时段 [PeakStart, PeakEnd)，按全局系统时区（timezone.Location）
	// 每天判定；仅支持当日区间，不支持跨天（如 22:00-次日02:00）。
	PeakScheduleCustom = "custom"
	// PeakScheduleDeepSeekOfficial 跟随 DeepSeek 官方峰谷时段：工作日 01:00–04:00 与
	// 06:00–10:00 UTC（北京时间 09–12、14–18），北京时间周六/周日全天低谷。
	// 与 DeepSeek 默认价卡的高峰 2× 价同源（isDeepSeekOfficialPeakAt），PeakStart/PeakEnd 不参与判定。
	PeakScheduleDeepSeekOfficial = "deepseek_official"
)

// IsValidPeakSchedule 判断高峰时段方案取值是否合法（空串按 custom 处理）。
func IsValidPeakSchedule(schedule string) bool {
	switch schedule {
	case "", PeakScheduleCustom, PeakScheduleDeepSeekOfficial:
		return true
	}
	return false
}

// EffectivePeakSchedule 返回分组实际使用的高峰时段方案（空串/未知值按 custom）。
func (g *Group) EffectivePeakSchedule() string {
	if g != nil && g.PeakSchedule == PeakScheduleDeepSeekOfficial {
		return PeakScheduleDeepSeekOfficial
	}
	return PeakScheduleCustom
}

// IsPeakAt 判定时刻 now 是否处于本分组生效的高峰时段。
//   - 未启用 / 未配置 / 配置非法（start>=end 或格式错误）→ false（安全降级为平时倍率）
//   - custom：左闭右开 [PeakStart, PeakEnd)，基于全局系统时区判定
//   - deepseek_official：见 isDeepSeekOfficialPeakAt
//
// 余额（standard）与订阅分组均适用。该方法是纯函数，便于单测。
func (g *Group) IsPeakAt(now time.Time) bool {
	if g == nil || !g.PeakRateEnabled {
		return false
	}
	if g.EffectivePeakSchedule() == PeakScheduleDeepSeekOfficial {
		return isDeepSeekOfficialPeakAt(now)
	}
	if g.PeakStart == "" || g.PeakEnd == "" {
		return false
	}
	start, ok1 := parseMinutes(g.PeakStart)
	end, ok2 := parseMinutes(g.PeakEnd)
	if !ok1 || !ok2 || start >= end {
		return false
	}
	t := now.In(timezone.Location())
	cur := t.Hour()*60 + t.Minute()
	return cur >= start && cur < end
}

// peakRateFor 返回高峰时段对某用户生效的 token 倍率（绝对值，不再与平时倍率相乘）。优先级：
//  1. 用户专属高峰倍率；
//  2. 用户专属倍率 × (分组高峰倍率 / 分组费率倍数)——按分组的峰谷比例推算；
//     分组费率倍数为 0 时比例无定义，退回分组高峰倍率；
//  3. 分组高峰倍率（PeakRateMultiplier）。
func (g *Group) peakRateFor(o UserGroupRateOverride) float64 {
	if o.PeakRate != nil {
		return *o.PeakRate
	}
	if o.Rate != nil && g.RateMultiplier > 0 {
		return *o.Rate * g.PeakRateMultiplier / g.RateMultiplier
	}
	return g.PeakRateMultiplier
}

// TokenRatesAt 返回分组在时刻 now 对某用户生效的 token 计费倍率：
//   - base：平时倍率 = 用户专属倍率 ?? 分组费率倍数；图片/视频按次倍率以它为基准，不受高峰影响；
//   - effective：处于高峰时段时为 peakRateFor(o)，否则等于 base。
func (g *Group) TokenRatesAt(o UserGroupRateOverride, now time.Time) (base, effective float64) {
	if g == nil {
		return 1.0, 1.0
	}
	base = g.RateMultiplier
	if o.Rate != nil {
		base = *o.Rate
	}
	if !g.IsPeakAt(now) {
		return base, base
	}
	return base, g.peakRateFor(o)
}

// PeakTokenRates 返回"处于高峰时"对某用户生效的平时倍率与高峰倍率，不依赖当前时刻，供展示/协议输出使用。
func (g *Group) PeakTokenRates(o UserGroupRateOverride) (base, peak float64) {
	if g == nil {
		return 1.0, 1.0
	}
	base = g.RateMultiplier
	if o.Rate != nil {
		base = *o.Rate
	}
	return base, g.peakRateFor(o)
}

// ValidatePeakRateConfig 是高峰倍率配置的唯一校验来源，供 handler 与 service 层共用。
// enabled=true 时：schedule 必须合法；custom 方案要求 start/end 合法且 end>start（不支持跨天）；
// peakRate 为高峰时段的实际倍率（绝对值），须 >=0 且有限。peakRate=0 表示高峰 token 请求免费。
// enabled=false 时放行（由 NormalizePeakRateConfig 兜底清洗）。余额与订阅分组均可启用。
func ValidatePeakRateConfig(enabled bool, schedule, start, end string, peakRate float64) error {
	if !enabled {
		return nil
	}
	if !IsValidPeakSchedule(schedule) {
		return fmt.Errorf("peak_schedule 取值非法：%q（可选 custom / deepseek_official）", schedule)
	}
	if math.IsNaN(peakRate) || math.IsInf(peakRate, 0) || peakRate < 0 {
		return errors.New("peak_rate_multiplier 不能为负")
	}
	if schedule == PeakScheduleDeepSeekOfficial {
		return nil
	}
	if start == "" || end == "" {
		return errors.New("自定义高峰时段需要填写 peak_start 与 peak_end")
	}
	st, okStart := parseMinutes(start)
	if !okStart {
		return fmt.Errorf("peak_start 格式应为 HH:MM，got %q", start)
	}
	en, okEnd := parseMinutes(end)
	if !okEnd {
		return fmt.Errorf("peak_end 格式应为 HH:MM，got %q", end)
	}
	if st >= en {
		return errors.New("peak_end 必须大于 peak_start（不支持跨天区间，如 22:00-02:00）")
	}
	return nil
}

// NormalizePeakRateConfig 归一化最终落库的高峰配置，CreateGroup 与 UpdateGroup 两条写路径共用（唯一收口）：
//   - schedule 空串归一为 custom；关闭高峰时未知方案也归一为 custom（启用时留给校验拒绝）；
//   - 关闭高峰时保留已配置的合法窗口与倍率（便于临时停用后再启用），
//     但清掉无法解析的时间串，非法倍率回退为平时倍率 baseRate，避免脏数据入库。
//
// 调用顺序为先归一化、后校验。
func NormalizePeakRateConfig(enabled bool, schedule, start, end string, peakRate, baseRate float64) (bool, string, string, string, float64) {
	if schedule == "" {
		schedule = PeakScheduleCustom
	}
	if !enabled {
		if !IsValidPeakSchedule(schedule) {
			schedule = PeakScheduleCustom
		}
		if _, ok := parseMinutes(start); !ok {
			start = ""
		}
		if _, ok := parseMinutes(end); !ok {
			end = ""
		}
		if math.IsNaN(peakRate) || math.IsInf(peakRate, 0) || peakRate < 0 {
			peakRate = baseRate
		}
	}
	return enabled, schedule, start, end, peakRate
}

// computePeakAwareMultipliers 计算最终 token 倍率与图片倍率。
// base 为平时倍率（用户专属 ?? 分组默认 ?? 系统默认，不含高峰），override 为用户在 apiKey 分组上的专属覆盖。
// 图片按次倍率基于 base 现算、不受高峰影响；token 倍率在高峰时段替换为 Group.peakRateFor(override)。
// gateway_service.recordUsageCore、openai_gateway_service.RecordUsage 与在途预扣共用此函数，
// 图片按张计费和使用独立倍率的生图 token 不受高峰影响，其余生图 token 沿用最终 token 倍率。
func computePeakAwareMultipliers(apiKey *APIKey, override UserGroupRateOverride, base float64, now time.Time) (text, image float64) {
	image = resolveImageRateMultiplier(apiKey, base)
	text = base
	if apiKey != nil && apiKey.Group != nil && apiKey.Group.IsPeakAt(now) {
		text = apiKey.Group.peakRateFor(override)
	}
	return
}

// validProfitControlRatio 判定 margin/buffer 是否为可落库的合法小数：[0,1) 且非 NaN/Inf。
func validProfitControlRatio(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0) && v >= 0 && v < 1
}

// NormalizeGroupPlatform 把创建分组时省略的 platform 归一化为默认平台。
// handler 的入参预校验必须与 CreateGroup 落库时用同一个归一化结果，否则
// 「省略 platform + 启用利润控制」会被 handler 以「平台不支持」400 掉，
// 而该分组本会被建成受支持的 anthropic 分组。
func NormalizeGroupPlatform(platform string) string {
	if platform == "" {
		return PlatformAnthropic
	}
	return platform
}

// ValidateProfitControlConfig 是分组利润控制配置的唯一校验来源，handler 与 service 层共用。
// enabled=true 时仅允许五个可计费平台分组；margin/buffer 各自 ∈ [0,1)，且 margin+buffer < 1
// （相加 >=1 时阈值 <=0，所有可核价账号都会被排除，视为配置错误而不是静默全黑）。
// enabled=false 时放行（不关心平台），由 Normalize 兜底清洗数值。
func ValidateProfitControlConfig(platform string, enabled bool, minMargin, safetyBuffer float64) error {
	if !enabled {
		return nil
	}
	if !profitControlPlatformSupported(platform) {
		return errors.New("利润控制仅支持 openai、anthropic、gemini、grok、antigravity 平台分组")
	}
	if !validProfitControlRatio(minMargin) {
		return fmt.Errorf("profit_min_margin 应为 [0,1) 的小数，got %v", minMargin)
	}
	if !validProfitControlRatio(safetyBuffer) {
		return fmt.Errorf("profit_safety_buffer 应为 [0,1) 的小数，got %v", safetyBuffer)
	}
	if minMargin+safetyBuffer >= 1 {
		return errors.New("profit_min_margin 与 profit_safety_buffer 之和必须小于 1，否则将排除全部账号")
	}
	return nil
}

// NormalizeProfitControlConfig 归一化最终落库的利润控制配置，CreateGroup 与 UpdateGroup 共用（唯一收口）：
//   - 非五个平台分组不携带利润控制，一律重置为默认（关、0、0）；
//   - 支持平台关闭开关时保留合法数值（便于再次启用），清洗 NaN/Inf/越界脏值。
//
// 与 ValidateProfitControlConfig 的分工同高峰倍率：先归一化、后校验，
// 使"openai 转其他平台"这类更新能静默清空利润配置而不是被校验拒绝。
func NormalizeProfitControlConfig(platform string, enabled bool, minMargin, safetyBuffer float64) (bool, float64, float64) {
	if !profitControlPlatformSupported(platform) {
		return false, 0, 0
	}
	if !enabled {
		if !validProfitControlRatio(minMargin) {
			minMargin = 0
		}
		if !validProfitControlRatio(safetyBuffer) {
			safetyBuffer = 0
		}
	}
	return enabled, minMargin, safetyBuffer
}

func profitControlPlatformSupported(platform string) bool {
	switch platform {
	case PlatformOpenAI, PlatformAnthropic, PlatformGemini, PlatformGrok, PlatformAntigravity:
		return true
	default:
		return false
	}
}

// GetSearchPricePer1k returns explicit search/tool price per 1k calls if configured.
func (g *Group) GetSearchPricePer1k() *float64 {
	if g == nil {
		return nil
	}
	return g.SearchPricePer1k
}
