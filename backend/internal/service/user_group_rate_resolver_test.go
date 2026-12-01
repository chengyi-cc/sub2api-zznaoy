package service

import (
	"context"
	"testing"
	"time"

	gocache "github.com/patrickmn/go-cache"
	"github.com/stretchr/testify/require"
)

type userGroupRateResolverRepoStub struct {
	UserGroupRateRepository

	rate  *float64
	err   error
	calls int
}

func (s *userGroupRateResolverRepoStub) GetByUserAndGroup(ctx context.Context, userID, groupID int64) (*float64, error) {
	s.calls++
	if s.err != nil {
		return nil, s.err
	}
	return s.rate, nil
}

func TestNewUserGroupRateResolver_Defaults(t *testing.T) {
	resolver := newUserGroupRateResolver(nil, nil, 0, nil, "")

	require.NotNil(t, resolver)
	require.NotNil(t, resolver.cache)
	require.Equal(t, defaultUserGroupRateCacheTTL, resolver.cacheTTL)
	require.NotNil(t, resolver.sf)
	require.Equal(t, "service.gateway", resolver.logComponent)
}

func TestUserGroupRateResolverResolve_FallbackForNilResolverAndInvalidIDs(t *testing.T) {
	var nilResolver *userGroupRateResolver
	require.Equal(t, 1.4, nilResolver.Resolve(context.Background(), 101, 202, 1.4))

	resolver := newUserGroupRateResolver(nil, nil, time.Second, nil, "service.test")
	require.Equal(t, 1.4, resolver.Resolve(context.Background(), 0, 202, 1.4))
	require.Equal(t, 1.4, resolver.Resolve(context.Background(), 101, 0, 1.4))
}

func TestUserGroupRateResolverResolve_InvalidCacheEntryLoadsRepoAndCaches(t *testing.T) {
	resetGatewayHotpathStatsForTest()

	rate := 1.7
	repo := &userGroupRateResolverRepoStub{rate: &rate}
	cache := gocache.New(time.Minute, time.Minute)
	cache.Set("101:202", "bad-cache", time.Minute)
	resolver := newUserGroupRateResolver(repo, cache, time.Minute, nil, "service.test")

	got := resolver.Resolve(context.Background(), 101, 202, 1.2)
	require.Equal(t, rate, got)
	require.Equal(t, 1, repo.calls)

	cached, ok := cache.Get("101:202")
	require.True(t, ok)
	override, isOverride := cached.(UserGroupRateOverride)
	require.True(t, isOverride, "缓存的是用户原始覆盖而非合并后的倍率")
	require.NotNil(t, override.Rate)
	require.Equal(t, rate, *override.Rate)
	require.Nil(t, override.PeakRate)

	hit, miss, load, _, fallback := GatewayUserGroupRateCacheStats()
	require.Equal(t, int64(0), hit)
	require.Equal(t, int64(1), miss)
	require.Equal(t, int64(1), load)
	require.Equal(t, int64(0), fallback)
}

func TestGatewayServiceGetUserGroupRateMultiplier_FallbacksAndUsesExistingResolver(t *testing.T) {
	var nilSvc *GatewayService
	require.Equal(t, 1.3, nilSvc.getUserGroupRateMultiplier(context.Background(), 101, 202, 1.3))

	rate := 1.9
	repo := &userGroupRateResolverRepoStub{rate: &rate}
	resolver := newUserGroupRateResolver(repo, nil, time.Minute, nil, "service.gateway")
	svc := &GatewayService{userGroupRateResolver: resolver}

	got := svc.getUserGroupRateMultiplier(context.Background(), 101, 202, 1.2)
	require.Equal(t, rate, got)
	require.Equal(t, 1, repo.calls)
}

type userGroupRateOverrideRepoStub struct {
	userGroupRateResolverRepoStub
	override UserGroupRateOverride
}

func (s *userGroupRateOverrideRepoStub) GetOverrideByUserAndGroup(ctx context.Context, userID, groupID int64) (UserGroupRateOverride, error) {
	s.calls++
	return s.override, s.err
}

// 仓储实现 UserGroupRateOverrideReader 时一次读出平时与专属高峰倍率；缓存不含分组默认值，
// 因此分组倍率修改后同一缓存项下 Resolve 立即返回新的分组默认值。
func TestUserGroupRateResolverResolveOverride_UsesOverrideReader(t *testing.T) {
	rate, peak := 0.05, 0.09
	repo := &userGroupRateOverrideRepoStub{override: UserGroupRateOverride{Rate: &rate, PeakRate: &peak}}
	resolver := newUserGroupRateResolver(repo, nil, time.Minute, nil, "service.test")

	got := resolver.ResolveOverride(context.Background(), 1, 2)
	require.NotNil(t, got.Rate)
	require.NotNil(t, got.PeakRate)
	require.Equal(t, 0.05, *got.Rate)
	require.Equal(t, 0.09, *got.PeakRate)
	require.Equal(t, 0.05, resolver.Resolve(context.Background(), 1, 2, 0.06))
	require.Equal(t, 1, repo.calls, "第二次读取命中缓存")

	empty := &userGroupRateOverrideRepoStub{}
	resolver = newUserGroupRateResolver(empty, nil, time.Minute, nil, "service.test")
	require.Equal(t, 0.06, resolver.Resolve(context.Background(), 1, 2, 0.06))
	require.Equal(t, 0.07, resolver.Resolve(context.Background(), 1, 2, 0.07), "分组默认值不进缓存")
	require.Equal(t, 1, empty.calls)
}
