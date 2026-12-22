package service

import (
	"context"
	"math"
	"testing"
	"time"

	"github.com/Wei-Shaw/sub2api/internal/pkg/timezone"
)

func init() {
	// 测试固定全局时区为 UTC，确保判定可复现。
	_ = timezone.Init("UTC")
}

// newPeakGroup 构造自定义时段的分组：平时倍率 1.0，高峰时段实际倍率 peakRate（绝对值）。
func newPeakGroup(enabled bool, start, end string, peakRate float64) *Group {
	return &Group{
		SubscriptionType:   "subscription",
		RateMultiplier:     1.0,
		PeakRateEnabled:    enabled,
		PeakSchedule:       PeakScheduleCustom,
		PeakStart:          start,
		PeakEnd:            end,
		PeakRateMultiplier: peakRate,
	}
}

func at(hour, min int) time.Time {
	return time.Date(2026, 6, 29, hour, min, 0, 0, time.UTC)
}

func ptrRate(v float64) *float64 { return &v }

func approxEqual(a, b float64) bool { return math.Abs(a-b) < 1e-9 }

func TestIsPeakAt_DisabledOrUnconfigured(t *testing.T) {
	cases := []struct {
		name string
		g    *Group
	}{
		{"disabled", newPeakGroup(false, "14:00", "18:00", 3.0)},
		{"empty start", newPeakGroup(true, "", "18:00", 3.0)},
		{"empty end", newPeakGroup(true, "14:00", "", 3.0)},
		{"invalid start>=end", newPeakGroup(true, "18:00", "14:00", 3.0)},
		{"equal start==end", newPeakGroup(true, "14:00", "14:00", 3.0)},
		{"malformed start", newPeakGroup(true, "99:99", "18:00", 3.0)},
		{"nil group", nil},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			if c.g.IsPeakAt(at(15, 0)) {
				t.Fatalf("expect off-peak")
			}
			if base, eff := c.g.TokenRatesAt(UserGroupRateOverride{}, at(15, 0)); base != eff {
				t.Fatalf("off-peak effective must equal base: base=%v eff=%v", base, eff)
			}
		})
	}
}

func TestIsPeakAt_CustomBoundaries(t *testing.T) {
	g := newPeakGroup(true, "14:00", "18:00", 3.0)
	cases := []struct {
		t    time.Time
		want bool
	}{
		{at(13, 59), false},
		{at(14, 0), true},
		{at(15, 30), true},
		{at(17, 59), true},
		{at(18, 0), false},
		{at(23, 0), false},
	}
	for _, c := range cases {
		t.Run(c.t.Format("15:04"), func(t *testing.T) {
			if got := g.IsPeakAt(c.t); got != c.want {
				t.Fatalf("at %s: expect %v, got %v", c.t.Format("15:04"), c.want, got)
			}
		})
	}
}

func TestIsPeakAt_RespectsTimezoneLocation(t *testing.T) {
	// 全局时区为 UTC。北京 15:00 = UTC 07:00，不在 [14:00,18:00)。
	nonUTC := time.Date(2026, 6, 29, 15, 0, 0, 0, mustLoad("Asia/Shanghai"))
	g := newPeakGroup(true, "14:00", "18:00", 3.0)
	if g.IsPeakAt(nonUTC) {
		t.Fatalf("expect off-peak (converted to UTC 07:00)")
	}
}

func mustLoad(name string) *time.Location {
	loc, err := time.LoadLocation(name)
	if err != nil {
		panic(err)
	}
	return loc
}

// 余额（standard）分组同样适用高峰倍率。
func TestIsPeakAt_StandardGroupSupported(t *testing.T) {
	g := newPeakGroup(true, "14:00", "18:00", 3.0)
	g.SubscriptionType = SubscriptionTypeStandard
	if !g.IsPeakAt(at(15, 30)) {
		t.Fatalf("standard group must honor peak window")
	}
	if _, eff := g.TokenRatesAt(UserGroupRateOverride{}, at(15, 30)); eff != 3.0 {
		t.Fatalf("standard group peak rate: got %v, want 3.0", eff)
	}
}

// deepseek_official 方案与 DeepSeek 默认价卡的高峰 2× 价同源：工作日北京 09–12、14–18，周末全天低谷；
// peak_start/peak_end 不参与判定。2026-08-24 为周一，2026-08-22 为周六。
func TestIsPeakAt_DeepSeekOfficialSchedule(t *testing.T) {
	g := &Group{
		RateMultiplier:     0.06,
		PeakRateEnabled:    true,
		PeakSchedule:       PeakScheduleDeepSeekOfficial,
		PeakStart:          "20:00", // 应被忽略
		PeakEnd:            "21:00",
		PeakRateMultiplier: 0.12,
	}
	mon := func(h, m int) time.Time { return time.Date(2026, 8, 24, h, m, 0, 0, time.UTC) }
	sat := func(h, m int) time.Time { return time.Date(2026, 8, 22, h, m, 0, 0, time.UTC) }
	cases := []struct {
		name string
		now  time.Time
		want bool
	}{
		{"weekday beijing 09:00", mon(1, 0), true},
		{"weekday beijing 11:59", mon(3, 59), true},
		{"weekday beijing 12:00", mon(4, 0), false},
		{"weekday beijing 13:30", mon(5, 30), false},
		{"weekday beijing 14:00", mon(6, 0), true},
		{"weekday beijing 17:59", mon(9, 59), true},
		{"weekday beijing 18:00", mon(10, 0), false},
		{"weekday beijing 04:00 (custom window ignored)", mon(20, 30), false},
		{"saturday beijing 10:00", sat(2, 0), false},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			if got := g.IsPeakAt(c.now); got != c.want {
				t.Fatalf("expect %v, got %v", c.want, got)
			}
			// 与默认价卡高峰判定完全一致
			if got := deepseekPeakMultiplierAt(c.now) > 1; got != c.want {
				t.Fatalf("group schedule and deepseek price card disagree at %v", c.now)
			}
		})
	}
}

// 客户场景：DeepSeek 余额分组，平时 0.06，DeepSeek 高峰时段 0.12。
func TestTokenRatesAt_CustomerScenario(t *testing.T) {
	g := &Group{
		SubscriptionType:   SubscriptionTypeStandard,
		RateMultiplier:     0.06,
		PeakRateEnabled:    true,
		PeakSchedule:       PeakScheduleDeepSeekOfficial,
		PeakRateMultiplier: 0.12,
	}
	peak := time.Date(2026, 8, 24, 2, 0, 0, 0, time.UTC)    // 周一北京 10:00
	offPeak := time.Date(2026, 8, 24, 5, 0, 0, 0, time.UTC) // 周一北京 13:00

	cases := []struct {
		name     string
		o        UserGroupRateOverride
		now      time.Time
		wantBase float64
		wantEff  float64
	}{
		{"group default peak", UserGroupRateOverride{}, peak, 0.06, 0.12},
		{"group default off-peak", UserGroupRateOverride{}, offPeak, 0.06, 0.06},
		{"user rate only, peak scales by group ratio", UserGroupRateOverride{Rate: ptrRate(0.05)}, peak, 0.05, 0.10},
		{"user rate only, off-peak", UserGroupRateOverride{Rate: ptrRate(0.05)}, offPeak, 0.05, 0.05},
		{"user rate + user peak", UserGroupRateOverride{Rate: ptrRate(0.05), PeakRate: ptrRate(0.09)}, peak, 0.05, 0.09},
		{"user rate + user peak, off-peak", UserGroupRateOverride{Rate: ptrRate(0.05), PeakRate: ptrRate(0.09)}, offPeak, 0.05, 0.05},
		{"user peak zero is free at peak", UserGroupRateOverride{Rate: ptrRate(0.05), PeakRate: ptrRate(0)}, peak, 0.05, 0},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			base, eff := g.TokenRatesAt(c.o, c.now)
			if !approxEqual(base, c.wantBase) || !approxEqual(eff, c.wantEff) {
				t.Fatalf("got base=%v eff=%v, want base=%v eff=%v", base, eff, c.wantBase, c.wantEff)
			}
		})
	}
}

// 分组平时倍率为 0 时峰谷比例无定义：用户专属倍率无专属高峰时退回分组高峰倍率。
func TestTokenRatesAt_ZeroGroupRateFallsBackToGroupPeak(t *testing.T) {
	g := newPeakGroup(true, "14:00", "18:00", 0.2)
	g.RateMultiplier = 0
	if _, eff := g.TokenRatesAt(UserGroupRateOverride{Rate: ptrRate(0.05)}, at(15, 0)); eff != 0.2 {
		t.Fatalf("got %v, want 0.2", eff)
	}
}

func TestPeakTokenRates_IndependentOfTime(t *testing.T) {
	g := newPeakGroup(false, "14:00", "18:00", 3.0) // 即使未启用也按"处于高峰"口径返回
	base, peak := g.PeakTokenRates(UserGroupRateOverride{Rate: ptrRate(0.5)})
	if base != 0.5 || !approxEqual(peak, 1.5) {
		t.Fatalf("got base=%v peak=%v", base, peak)
	}
}

func TestValidatePeakRateConfig(t *testing.T) {
	cases := []struct {
		name     string
		enabled  bool
		schedule string
		start    string
		end      string
		rate     float64
		wantErr  bool
	}{
		{"disabled passes through", false, "", "", "", 0, false},
		{"disabled ignores bad schedule", false, "bogus", "", "", 0, false},
		{"custom enabled valid", true, PeakScheduleCustom, "14:00", "18:00", 3.0, false},
		{"empty schedule treated as custom", true, "", "14:00", "18:00", 3.0, false},
		{"unknown schedule rejected", true, "bogus", "14:00", "18:00", 3.0, true},
		{"deepseek official needs no window", true, PeakScheduleDeepSeekOfficial, "", "", 0.12, false},
		{"deepseek official negative rate", true, PeakScheduleDeepSeekOfficial, "", "", -1, true},
		{"enabled empty start", true, PeakScheduleCustom, "", "18:00", 1.0, true},
		{"enabled empty end", true, PeakScheduleCustom, "14:00", "", 1.0, true},
		{"enabled malformed start", true, PeakScheduleCustom, "99:99", "18:00", 1.0, true},
		{"enabled malformed end", true, PeakScheduleCustom, "14:00", "25:00", 1.0, true},
		{"enabled equal start==end", true, PeakScheduleCustom, "14:00", "14:00", 1.0, true},
		{"enabled cross-day rejected", true, PeakScheduleCustom, "22:00", "02:00", 1.0, true},
		{"enabled negative rate", true, PeakScheduleCustom, "14:00", "18:00", -0.5, true},
		{"enabled NaN rate", true, PeakScheduleCustom, "14:00", "18:00", math.NaN(), true},
		{"enabled zero rate allowed", true, PeakScheduleCustom, "14:00", "18:00", 0, false},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			err := ValidatePeakRateConfig(c.enabled, c.schedule, c.start, c.end, c.rate)
			if c.wantErr && err == nil {
				t.Fatalf("expect error, got nil")
			}
			if !c.wantErr && err != nil {
				t.Fatalf("expect no error, got %v", err)
			}
		})
	}
}

func TestNormalizePeakRateConfig(t *testing.T) {
	enabled, schedule, start, end, rate := NormalizePeakRateConfig(true, "", "14:00", "18:00", 0.12, 0.06)
	if !enabled || schedule != PeakScheduleCustom || start != "14:00" || end != "18:00" || rate != 0.12 {
		t.Fatalf("enabled config must pass through (schedule defaulted): %v %q %q %q %v", enabled, schedule, start, end, rate)
	}
	enabled, schedule, start, end, rate = NormalizePeakRateConfig(false, "bogus", "9:99", "18:00", -1, 0.06)
	if enabled || schedule != PeakScheduleCustom || start != "" || end != "18:00" || rate != 0.06 {
		t.Fatalf("disabled config must be cleaned: %v %q %q %q %v", enabled, schedule, start, end, rate)
	}
	_, schedule, _, _, _ = NormalizePeakRateConfig(false, PeakScheduleDeepSeekOfficial, "", "", 0.12, 0.06)
	if schedule != PeakScheduleDeepSeekOfficial {
		t.Fatalf("valid schedule must be kept while disabled, got %q", schedule)
	}
}

// TestPeakMultiplier_GatewayBillingSequence 调用 gateway_service.recordUsageCore、
// openai_gateway_service.RecordUsage 与在途预扣共用的 computePeakAwareMultipliers，验证：
// 图片按次倍率基于平时倍率算出且不受高峰影响，高峰只替换 token 倍率。
func TestPeakMultiplier_GatewayBillingSequence(t *testing.T) {
	const baseMultiplier = 0.8
	group := newPeakGroup(true, "14:00", "18:00", 2.4)
	group.RateMultiplier = baseMultiplier
	apiKey := &APIKey{Group: group}

	t.Run("peak hour replaces token multiplier only", func(t *testing.T) {
		tokenMultiplier, imageMultiplier := computePeakAwareMultipliers(apiKey, UserGroupRateOverride{}, baseMultiplier, at(15, 30))
		if !approxEqual(imageMultiplier, baseMultiplier) {
			t.Fatalf("image multiplier must not be affected by peak: got %v, want %v", imageMultiplier, baseMultiplier)
		}
		if !approxEqual(tokenMultiplier, 2.4) {
			t.Fatalf("token multiplier should be group peak rate: got %v, want 2.4", tokenMultiplier)
		}
	})

	t.Run("user override scales by group ratio at peak", func(t *testing.T) {
		userRate := 0.4
		tokenMultiplier, imageMultiplier := computePeakAwareMultipliers(apiKey, UserGroupRateOverride{Rate: &userRate}, userRate, at(15, 30))
		if !approxEqual(imageMultiplier, userRate) {
			t.Fatalf("image multiplier: got %v, want %v", imageMultiplier, userRate)
		}
		if !approxEqual(tokenMultiplier, 1.2) { // 0.4 × 2.4/0.8
			t.Fatalf("token multiplier: got %v, want 1.2", tokenMultiplier)
		}
	})

	t.Run("off-peak leaves both multipliers at base", func(t *testing.T) {
		tokenMultiplier, imageMultiplier := computePeakAwareMultipliers(apiKey, UserGroupRateOverride{}, baseMultiplier, at(20, 0))
		if !approxEqual(imageMultiplier, baseMultiplier) || !approxEqual(tokenMultiplier, baseMultiplier) {
			t.Fatalf("off-peak: token=%v image=%v, want both %v", tokenMultiplier, imageMultiplier, baseMultiplier)
		}
	})

	t.Run("image independent mode decoupled from peak", func(t *testing.T) {
		indGroup := newPeakGroup(true, "14:00", "18:00", 2.4)
		indGroup.RateMultiplier = baseMultiplier
		indGroup.ImageRateIndependent = true
		indGroup.ImageRateMultiplier = 0.5
		tokenMultiplier, imageMultiplier := computePeakAwareMultipliers(&APIKey{Group: indGroup}, UserGroupRateOverride{}, baseMultiplier, at(15, 30))
		if !approxEqual(imageMultiplier, 0.5) {
			t.Fatalf("independent image multiplier: got %v, want 0.5", imageMultiplier)
		}
		if !approxEqual(tokenMultiplier, 2.4) {
			t.Fatalf("token multiplier: got %v, want 2.4", tokenMultiplier)
		}
	})

	t.Run("nil api key degrades to base multipliers", func(t *testing.T) {
		tokenMultiplier, imageMultiplier := computePeakAwareMultipliers(nil, UserGroupRateOverride{}, baseMultiplier, at(15, 30))
		if !approxEqual(tokenMultiplier, baseMultiplier) || !approxEqual(imageMultiplier, baseMultiplier) {
			t.Fatalf("nil key: token=%v image=%v", tokenMultiplier, imageMultiplier)
		}
	})
}

// TestPeakMultiplier_SnapshotRoundTrip 防回归：认证缓存快照（APIKeyAuthGroupSnapshot）
// 必须携带全部高峰字段（含 peak_schedule），否则扣费路径拿到的 apiKey.Group 缺字段、高峰倍率失效。
func TestPeakMultiplier_SnapshotRoundTrip(t *testing.T) {
	group := newPeakGroup(true, "14:00", "18:00", 3.0)
	group.PeakSchedule = PeakScheduleDeepSeekOfficial
	price8K := 0.75
	group.ImagePrice8K = &price8K
	apiKey := &APIKey{
		User:  &User{ID: 1, Status: StatusActive, Role: RoleUser},
		Group: group,
	}
	svc := &APIKeyService{}

	snapshot := svc.snapshotFromAPIKey(context.Background(), apiKey)
	if snapshot == nil || snapshot.Group == nil {
		t.Fatalf("snapshot or snapshot.Group must not be nil")
	}
	// v29 在自有版本和上游中携带不同的分组字段，两个来源的旧缓存都应失效。
	legacy := *snapshot
	legacy.Version = 29
	if _, hit, err := svc.applyAuthCacheEntry("k", &APIKeyAuthCacheEntry{Snapshot: &legacy}); err != nil || hit {
		t.Fatalf("incompatible v29 snapshot: hit=%v err=%v", hit, err)
	}
	restored := svc.snapshotToAPIKey("k", snapshot)
	if restored.Group == nil {
		t.Fatalf("restored.Group must not be nil")
	}

	if price := restored.Group.GetImagePrice("8K"); price == nil || *price != price8K {
		t.Fatalf("8K price lost in snapshot round-trip: %v", price)
	}
	if !restored.Group.PeakRateEnabled ||
		restored.Group.PeakSchedule != PeakScheduleDeepSeekOfficial ||
		restored.Group.PeakStart != "14:00" ||
		restored.Group.PeakEnd != "18:00" ||
		restored.Group.PeakRateMultiplier != 3.0 {
		t.Fatalf("peak fields lost in snapshot round-trip: %+v", restored.Group)
	}
	weekdayPeak := time.Date(2026, 8, 24, 2, 0, 0, 0, time.UTC)
	if _, eff := restored.Group.TokenRatesAt(UserGroupRateOverride{}, weekdayPeak); eff != 3.0 {
		t.Fatalf("peak rate after round-trip: got %v, want 3.0", eff)
	}
}
