package handler

import (
	"log/slog"
	"net/http"
	"strings"
	"time"

	"github.com/Wei-Shaw/sub2api/internal/config"
	"github.com/Wei-Shaw/sub2api/internal/pkg/timezone"
	middleware2 "github.com/Wei-Shaw/sub2api/internal/server/middleware"
	"github.com/Wei-Shaw/sub2api/internal/service"
	"github.com/gin-gonic/gin"
)

const keyBillingInfoSchemaVersion = 1

type keyBillingInfoResponse struct {
	*service.BillingGroupInfo
	Object                 string   `json:"object"`
	SchemaVersion          int      `json:"schema_version"`
	BillingScope           string   `json:"billing_scope"`
	GroupRateMultiplier    float64  `json:"group_rate_multiplier"`
	UserRateMultiplier     *float64 `json:"user_rate_multiplier,omitempty"`
	ResolvedRateMultiplier float64  `json:"resolved_rate_multiplier"`
	PeakRateEnabled        bool     `json:"peak_rate_enabled"`
	// PeakSchedule 为 schema v1 的可选扩展：custom（单一时段，带 peak_start/peak_end/timezone）
	// 或 deepseek_official（DeepSeek 官方峰谷时段，不带 peak_start/peak_end）。
	// 不认识本字段的旧解析方会因缺 peak_start/peak_end 拒绝 deepseek_official 响应（显式失败而非错算）。
	PeakSchedule            *string   `json:"peak_schedule,omitempty"`
	PeakStart               *string   `json:"peak_start,omitempty"`
	PeakEnd                 *string   `json:"peak_end,omitempty"`
	PeakRateMultiplier      *float64  `json:"peak_rate_multiplier,omitempty"`
	AppliedPeakMultiplier   *float64  `json:"applied_peak_multiplier,omitempty"`
	EffectiveRateMultiplier float64   `json:"effective_rate_multiplier"`
	Timezone                *string   `json:"timezone,omitempty"`
	ObservedAt              time.Time `json:"observed_at"`
}

// KeyBillingInfo returns the token billing multiplier effective for the authenticated API key.
// GET /v1/sub2api/billing (include=group also returns the group's display name and description).
func (h *GatewayHandler) KeyBillingInfo(c *gin.Context) {
	apiKey, ok := middleware2.GetAPIKeyFromContext(c)
	if !ok {
		h.errorResponse(c, http.StatusUnauthorized, "authentication_error", "Invalid API key")
		return
	}
	if h.cfg != nil && h.cfg.RunMode == config.RunModeSimple {
		h.errorResponse(c, http.StatusNotFound, "not_found_error", "Billing information is not supported in simple mode")
		return
	}
	if apiKey.GroupID == nil {
		h.errorResponse(c, http.StatusForbidden, "permission_error", "API key is not assigned to a group")
		return
	}
	if apiKey.Group == nil {
		h.errorResponse(c, http.StatusInternalServerError, "api_error", "Billing information is unavailable")
		return
	}

	override, ok := h.resolveKeyBillingRate(c, apiKey)
	if !ok {
		h.errorResponse(c, http.StatusInternalServerError, "api_error", "Billing information is unavailable")
		return
	}

	info := buildKeyBillingInfo(apiKey, override, timezone.Now())
	if keyBillingIncludes(c, "group") {
		group, err := h.apiKeyService.GetBillingGroupInfo(c.Request.Context(), *apiKey.GroupID, c.GetHeader("Accept-Language"))
		if err != nil {
			slog.WarnContext(c.Request.Context(), "billing group display text unavailable", "group_id", *apiKey.GroupID, "error", err)
		} else {
			info.BillingGroupInfo = group
		}
	}
	c.Header("Cache-Control", "no-store")
	c.JSON(http.StatusOK, info)
}

// keyBillingIncludes reports whether the caller asked for an optional response section.
// include is a comma-separated list and may be repeated, so a client can request several
// sections in one call (include=group,other or include=group&include=other); unknown sections
// are ignored. An exact-match comparison would stop returning the group as soon as a second
// section exists.
func keyBillingIncludes(c *gin.Context, section string) bool {
	for _, value := range c.QueryArray("include") {
		for _, item := range strings.Split(value, ",") {
			if strings.TrimSpace(item) == section {
				return true
			}
		}
	}
	return false
}

func (h *GatewayHandler) resolveKeyBillingRate(c *gin.Context, apiKey *service.APIKey) (service.UserGroupRateOverride, bool) {
	switch apiKey.Group.Platform {
	case service.PlatformOpenAI, service.PlatformGrok:
		if h.openAIGatewayService == nil {
			return service.UserGroupRateOverride{}, false
		}
		return h.openAIGatewayService.ResolveUserGroupRateOverride(c.Request.Context(), apiKey.UserID, *apiKey.GroupID), true
	default:
		if h.gatewayService == nil {
			return service.UserGroupRateOverride{}, false
		}
		return h.gatewayService.ResolveUserGroupRateOverride(c.Request.Context(), apiKey.UserID, *apiKey.GroupID), true
	}
}

// buildKeyBillingInfo 按 schema v1 语义输出：resolved_rate_multiplier 为平时倍率，
// peak_rate_multiplier / applied_peak_multiplier 为相对 resolved 的因子
// （effective = resolved × applied）。分组内部存的是高峰绝对倍率，这里换算为因子以保持协议兼容；
// 平时倍率为 0 时因子无定义，按 1 输出（旧解析方会因 effective 不一致而显式拒绝）。
func buildKeyBillingInfo(apiKey *service.APIKey, override service.UserGroupRateOverride, now time.Time) keyBillingInfoResponse {
	groupRate := apiKey.Group.RateMultiplier
	var userRate *float64
	if override.Rate != nil {
		v := *override.Rate
		userRate = &v
	}
	resolvedRate, effectiveRate := apiKey.Group.TokenRatesAt(override, now)
	appliedPeak := 1.0
	if resolvedRate > 0 {
		appliedPeak = effectiveRate / resolvedRate
	}

	response := keyBillingInfoResponse{
		Object:                  "sub2api.key_billing",
		SchemaVersion:           keyBillingInfoSchemaVersion,
		BillingScope:            "token",
		GroupRateMultiplier:     groupRate,
		UserRateMultiplier:      userRate,
		ResolvedRateMultiplier:  resolvedRate,
		PeakRateEnabled:         apiKey.Group.PeakRateEnabled,
		EffectiveRateMultiplier: effectiveRate,
		ObservedAt:              now.UTC(),
	}
	if apiKey.Group.PeakRateEnabled {
		// 高峰因子：以"处于高峰时"的生效倍率相对平时倍率换算，与当前是否处于高峰无关。
		peakFactor := 1.0
		if resolvedRate > 0 {
			_, peakEffective := apiKey.Group.PeakTokenRates(override)
			peakFactor = peakEffective / resolvedRate
		}
		schedule := apiKey.Group.EffectivePeakSchedule()
		response.PeakSchedule = &schedule
		if schedule == service.PeakScheduleCustom {
			start, end := apiKey.Group.PeakStart, apiKey.Group.PeakEnd
			response.PeakStart = &start
			response.PeakEnd = &end
		}
		response.PeakRateMultiplier = &peakFactor
		response.AppliedPeakMultiplier = &appliedPeak
		tz := timezone.Location().String()
		response.Timezone = &tz
	}
	return response
}
