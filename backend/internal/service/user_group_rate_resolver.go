package service

import (
	"context"
	"fmt"
	"time"

	"github.com/Wei-Shaw/sub2api/internal/pkg/logger"
	gocache "github.com/patrickmn/go-cache"
	"golang.org/x/sync/singleflight"
)

type userGroupRateResolver struct {
	repo         UserGroupRateRepository
	cache        *gocache.Cache
	cacheTTL     time.Duration
	sf           *singleflight.Group
	logComponent string
}

func newUserGroupRateResolver(repo UserGroupRateRepository, cache *gocache.Cache, cacheTTL time.Duration, sf *singleflight.Group, logComponent string) *userGroupRateResolver {
	if cacheTTL <= 0 {
		cacheTTL = defaultUserGroupRateCacheTTL
	}
	if cache == nil {
		cache = gocache.New(cacheTTL, time.Minute)
	}
	if logComponent == "" {
		logComponent = "service.gateway"
	}
	if sf == nil {
		sf = &singleflight.Group{}
	}

	return &userGroupRateResolver{
		repo:         repo,
		cache:        cache,
		cacheTTL:     cacheTTL,
		sf:           sf,
		logComponent: logComponent,
	}
}

// Resolve 返回用户在分组的平时倍率：用户专属倍率 ?? groupDefaultMultiplier。
func (r *userGroupRateResolver) Resolve(ctx context.Context, userID, groupID int64, groupDefaultMultiplier float64) float64 {
	override := r.ResolveOverride(ctx, userID, groupID)
	if override.Rate != nil {
		return *override.Rate
	}
	return groupDefaultMultiplier
}

// ResolveOverride 返回用户在分组的专属倍率覆盖（平时 + 高峰，均可能为 nil）。
// 缓存的是用户原始覆盖而非与分组默认值合并后的结果，分组倍率修改即时生效，不受缓存 TTL 影响。
// 读库失败时返回空覆盖（即沿用分组配置），与历史"回退分组默认"行为一致。
func (r *userGroupRateResolver) ResolveOverride(ctx context.Context, userID, groupID int64) UserGroupRateOverride {
	if r == nil || userID <= 0 || groupID <= 0 {
		return UserGroupRateOverride{}
	}

	key := fmt.Sprintf("%d:%d", userID, groupID)
	if r.cache != nil {
		if cached, ok := r.cache.Get(key); ok {
			if override, castOK := cached.(UserGroupRateOverride); castOK {
				userGroupRateCacheHitTotal.Add(1)
				return override
			}
		}
	}
	if r.repo == nil {
		return UserGroupRateOverride{}
	}
	userGroupRateCacheMissTotal.Add(1)

	value, err, shared := r.sf.Do(key, func() (any, error) {
		if r.cache != nil {
			if cached, ok := r.cache.Get(key); ok {
				if override, castOK := cached.(UserGroupRateOverride); castOK {
					userGroupRateCacheHitTotal.Add(1)
					return override, nil
				}
			}
		}

		userGroupRateCacheLoadTotal.Add(1)
		override, repoErr := r.loadOverride(ctx, userID, groupID)
		if repoErr != nil {
			return nil, repoErr
		}
		if r.cache != nil {
			r.cache.Set(key, override, r.cacheTTL)
		}
		return override, nil
	})
	if shared {
		userGroupRateCacheSFSharedTotal.Add(1)
	}
	if err != nil {
		userGroupRateCacheFallbackTotal.Add(1)
		logger.LegacyPrintf(r.logComponent, "get user group rate failed, fallback to group default: user=%d group=%d err=%v", userID, groupID, err)
		return UserGroupRateOverride{}
	}

	override, ok := value.(UserGroupRateOverride)
	if !ok {
		userGroupRateCacheFallbackTotal.Add(1)
		return UserGroupRateOverride{}
	}
	return override
}

func (r *userGroupRateResolver) loadOverride(ctx context.Context, userID, groupID int64) (UserGroupRateOverride, error) {
	if reader, ok := r.repo.(UserGroupRateOverrideReader); ok {
		return reader.GetOverrideByUserAndGroup(ctx, userID, groupID)
	}
	rate, err := r.repo.GetByUserAndGroup(ctx, userID, groupID)
	if err != nil {
		return UserGroupRateOverride{}, err
	}
	return UserGroupRateOverride{Rate: rate}, nil
}
