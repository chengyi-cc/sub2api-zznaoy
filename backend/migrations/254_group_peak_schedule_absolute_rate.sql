-- 分组高峰倍率改造：
--   1. groups.peak_schedule：高峰时段方案。custom = 自定义 [peak_start, peak_end)；
--      deepseek_official = 跟随 DeepSeek 官方峰谷时段（工作日北京时间 09-12、14-18，周末全天低谷）。
--   2. groups.peak_rate_multiplier 语义由"叠加在 rate_multiplier 上的因子"改为"高峰时段的实际倍率（绝对值）"，
--      存量数据按 rate_multiplier × peak_rate_multiplier 换算，换算后计费结果不变。
--      换算与加列放在同一判断内，仅在 peak_schedule 列首次创建时执行一次，重复执行不会二次换算。
--   3. user_group_rate_multipliers.peak_rate_multiplier：用户专属高峰倍率（绝对值）；
--      NULL 表示按分组峰谷比例由用户专属倍率推算。
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM information_schema.columns
        WHERE table_schema = current_schema()
          AND table_name = 'groups'
          AND column_name = 'peak_schedule'
    ) THEN
        ALTER TABLE groups ADD COLUMN peak_schedule VARCHAR(32) NOT NULL DEFAULT 'custom';
        UPDATE groups SET peak_rate_multiplier = ROUND(rate_multiplier * peak_rate_multiplier, 4);
    END IF;
END $$;

COMMENT ON COLUMN groups.peak_schedule IS '高峰时段方案：custom=自定义 [peak_start, peak_end)；deepseek_official=跟随 DeepSeek 官方峰谷时段';
COMMENT ON COLUMN groups.peak_rate_multiplier IS '高峰时段的实际 token 倍率（绝对值，替代 rate_multiplier）';

ALTER TABLE user_group_rate_multipliers
    ADD COLUMN IF NOT EXISTS peak_rate_multiplier DECIMAL(10,4) NULL;

COMMENT ON COLUMN user_group_rate_multipliers.peak_rate_multiplier IS '用户专属高峰倍率（绝对值）；NULL 表示按分组峰谷比例由专属倍率推算。依附于 rate_multiplier，清空专属倍率时一并清空。';
