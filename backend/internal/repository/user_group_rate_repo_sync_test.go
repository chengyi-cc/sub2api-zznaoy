package repository

import (
	"context"
	"database/sql"
	"errors"
	"testing"

	"github.com/DATA-DOG/go-sqlmock"
	"github.com/Wei-Shaw/sub2api/internal/service"
	"github.com/lib/pq"
	"github.com/stretchr/testify/require"
)

func TestSyncGroupRateMultipliersCommitsInOneTransaction(t *testing.T) {
	db, mock, err := sqlmock.New()
	require.NoError(t, err)
	t.Cleanup(func() { _ = db.Close() })
	repo := NewUserGroupRateRepository(db)

	mock.ExpectBegin()
	// 清空专属倍率时一并清空依附其上的专属高峰倍率。
	mock.ExpectExec(`UPDATE user_group_rate_multipliers\s+SET rate_multiplier = NULL, peak_rate_multiplier = NULL`).
		WithArgs(int64(10), sqlmock.AnyArg()).
		WillReturnResult(sqlmock.NewResult(0, 1))
	mock.ExpectExec("DELETE FROM user_group_rate_multipliers").
		WithArgs(int64(10)).
		WillReturnResult(sqlmock.NewResult(0, 0))
	mock.ExpectExec(`INSERT INTO user_group_rate_multipliers \(user_id, group_id, rate_multiplier, peak_rate_multiplier`).
		WithArgs(int64(10), sqlmock.AnyArg(), sqlmock.AnyArg(), sqlmock.AnyArg(), sqlmock.AnyArg()).
		WillReturnResult(sqlmock.NewResult(0, 1))
	mock.ExpectCommit()

	peak := 2.0
	err = repo.SyncGroupRateMultipliers(context.Background(), 10, []service.GroupRateMultiplierInput{
		{UserID: 1, RateMultiplier: 1.5, PeakRateMultiplier: &peak},
		{UserID: 2, RateMultiplier: 1.2},
	})
	require.NoError(t, err)
	require.NoError(t, mock.ExpectationsWereMet())
}

func TestSyncGroupRateMultipliersRollsBackOnInsertFailure(t *testing.T) {
	db, mock, err := sqlmock.New()
	require.NoError(t, err)
	t.Cleanup(func() { _ = db.Close() })
	repo := NewUserGroupRateRepository(db)

	mock.ExpectBegin()
	mock.ExpectExec("UPDATE user_group_rate_multipliers").
		WithArgs(int64(10), sqlmock.AnyArg()).
		WillReturnResult(sqlmock.NewResult(0, 2))
	mock.ExpectExec("DELETE FROM user_group_rate_multipliers").
		WithArgs(int64(10)).
		WillReturnResult(sqlmock.NewResult(0, 1))
	mock.ExpectExec("INSERT INTO user_group_rate_multipliers").
		WithArgs(int64(10), sqlmock.AnyArg(), sqlmock.AnyArg(), sqlmock.AnyArg(), sqlmock.AnyArg()).
		WillReturnError(errors.New("insert failed"))
	mock.ExpectRollback()

	err = repo.SyncGroupRateMultipliers(context.Background(), 10, []service.GroupRateMultiplierInput{
		{UserID: 1, RateMultiplier: 1.5},
	})
	require.ErrorContains(t, err, "insert failed")
	require.NoError(t, mock.ExpectationsWereMet(), "the destructive UPDATE/DELETE must be rolled back")
}

func TestSyncGroupRPMOverridesCommitsInOneTransaction(t *testing.T) {
	db, mock, err := sqlmock.New()
	require.NoError(t, err)
	t.Cleanup(func() { _ = db.Close() })
	repo := NewUserGroupRateRepository(db)

	override := 5
	mock.ExpectBegin()
	mock.ExpectExec("UPDATE user_group_rate_multipliers").
		WithArgs(int64(10), sqlmock.AnyArg()).
		WillReturnResult(sqlmock.NewResult(0, 1))
	mock.ExpectExec("DELETE FROM user_group_rate_multipliers").
		WithArgs(int64(10)).
		WillReturnResult(sqlmock.NewResult(0, 0))
	mock.ExpectExec("INSERT INTO user_group_rate_multipliers").
		WithArgs(int64(10), sqlmock.AnyArg(), sqlmock.AnyArg(), sqlmock.AnyArg()).
		WillReturnResult(sqlmock.NewResult(0, 1))
	mock.ExpectCommit()

	err = repo.SyncGroupRPMOverrides(context.Background(), 10, []service.GroupRPMOverrideInput{
		{UserID: 1, RPMOverride: &override},
	})
	require.NoError(t, err)
	require.NoError(t, mock.ExpectationsWereMet())
}

func TestSyncGroupRPMOverridesRollsBackOnInsertFailure(t *testing.T) {
	db, mock, err := sqlmock.New()
	require.NoError(t, err)
	t.Cleanup(func() { _ = db.Close() })
	repo := NewUserGroupRateRepository(db)

	override := 5
	mock.ExpectBegin()
	mock.ExpectExec("UPDATE user_group_rate_multipliers").
		WithArgs(int64(10), sqlmock.AnyArg()).
		WillReturnResult(sqlmock.NewResult(0, 2))
	mock.ExpectExec("DELETE FROM user_group_rate_multipliers").
		WithArgs(int64(10)).
		WillReturnResult(sqlmock.NewResult(0, 1))
	mock.ExpectExec("INSERT INTO user_group_rate_multipliers").
		WithArgs(int64(10), sqlmock.AnyArg(), sqlmock.AnyArg(), sqlmock.AnyArg()).
		WillReturnError(errors.New("insert failed"))
	mock.ExpectRollback()

	err = repo.SyncGroupRPMOverrides(context.Background(), 10, []service.GroupRPMOverrideInput{
		{UserID: 1, RPMOverride: &override},
	})
	require.ErrorContains(t, err, "insert failed")
	require.NoError(t, mock.ExpectationsWereMet(), "the destructive UPDATE/DELETE must be rolled back")
}

func TestDedupeGroupRateMultiplierEntriesKeepsLastValue(t *testing.T) {
	got := dedupeGroupRateMultiplierEntries([]service.GroupRateMultiplierInput{
		{UserID: 1, RateMultiplier: 1},
		{UserID: 2, RateMultiplier: 2},
		{UserID: 1, RateMultiplier: 3},
	})
	require.Equal(t, []service.GroupRateMultiplierInput{
		{UserID: 1, RateMultiplier: 3},
		{UserID: 2, RateMultiplier: 2},
	}, got)
}

func TestDedupeGroupRPMOverrideEntriesKeepsLastValue(t *testing.T) {
	five := 5
	got := dedupeGroupRPMOverrideEntries([]service.GroupRPMOverrideInput{
		{UserID: 1},
		{UserID: 2, RPMOverride: &five},
		{UserID: 1, RPMOverride: &five},
	})
	require.Len(t, got, 2)
	require.Equal(t, int64(1), got[0].UserID)
	require.Equal(t, &five, got[0].RPMOverride)
	require.Equal(t, int64(2), got[1].UserID)
}

// 专属高峰倍率可空：pq.Array([]sql.NullFloat64) 必须把未设置项编码为 SQL NULL，
// 否则 unnest(...::double precision[]) 会把"留空=按比例推算"写成 0（高峰免费）。
func TestGroupRatePeakArrayEncodesNull(t *testing.T) {
	value, err := pq.Array([]sql.NullFloat64{{Float64: 0.09, Valid: true}, {}}).Value()
	require.NoError(t, err)
	require.Equal(t, "{0.09,NULL}", value)
}
