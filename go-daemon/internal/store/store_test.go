package store

import (
	"fmt"
	"path/filepath"
	"regexp"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/xiaoxiaoniu1/modelscope51-personal-agent/go-daemon/internal/types"
)

func checkErr(t *testing.T, err error) {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
}

func openTestStore(t *testing.T, path string) *Store {
	t.Helper()
	s, err := Open(path)
	checkErr(t, err)
	t.Cleanup(func() { checkErr(t, s.Close()) })
	return s
}

func initTestRun(t *testing.T, s *Store) string {
	t.Helper()
	id, err := s.InitRun("", "fresh")
	checkErr(t, err)
	return id
}

func notification(id string, rev int) types.OutboxEntry {
	return types.OutboxEntry{
		DeliveryID: id, Owner: "user", MatterKey: "task", MatterRev: rev,
		PolicyRev: 1, Route: types.RouteNotify, Status: "pending",
	}
}

func TestFreshAndResumeOnDisk(t *testing.T) {
	path := filepath.Join(t.TempDir(), "runs.sqlite")
	s := openTestStore(t, path)
	first := initTestRun(t, s)
	var journal string
	checkErr(t, s.db.QueryRow("PRAGMA journal_mode").Scan(&journal))
	if journal != "wal" {
		t.Fatalf("journal_mode = %q", journal)
	}
	env := types.SignalEnvelope{Owner: "user", Source: "inbox", EventID: "event", Modality: types.ModalityText}
	added, err := s.RecordEventIfNew(first, env)
	checkErr(t, err)
	if !added {
		t.Fatal("first event rejected")
	}
	entry := notification("delivery", 1)
	entry.RunID, entry.RequestID = "default", "request"
	entry.IdempotencyKey = entry.DefaultKey(entry.RunID)
	_, _, err = s.CommitMatterAndOutbox(first, nil, &entry, true)
	checkErr(t, err)
	checkErr(t, s.RecordUsage(first, types.UsageRecord{RequestID: entry.RequestID, Attempt: 1, PromptTokens: 8}))

	reopened := openTestStore(t, path)
	second, err := reopened.InitRun(first, "fresh")
	checkErr(t, err)
	if second == first || !regexp.MustCompile(`^run-[a-f0-9]{12}$`).MatchString(second) || reopened.DefaultRunID() != second {
		t.Fatalf("fresh run %q after %q", second, first)
	}
	added, err = reopened.RecordEventIfNew(second, env)
	checkErr(t, err)
	out, err := reopened.ListOutbox(second)
	checkErr(t, err)
	usage, err := reopened.ListUsage(second)
	checkErr(t, err)
	if !added || len(out) != 0 || len(usage) != 0 {
		t.Fatal("fresh run inherited prior events, deliveries or usage")
	}
	resumed, err := reopened.InitRun(first, "resume")
	checkErr(t, err)
	entry.DeliveryID = "retry"
	inserted, _, err := reopened.CommitMatterAndOutbox(resumed, nil, &entry, true)
	checkErr(t, err)
	if inserted {
		t.Fatal("different delivery IDs bypassed the same pending idempotency key")
	}
	added, err = reopened.RecordEventIfNew(resumed, env)
	checkErr(t, err)
	out, err = reopened.ListOutbox(resumed)
	checkErr(t, err)
	usage, err = reopened.ListUsage(resumed)
	checkErr(t, err)
	if resumed != first || reopened.DefaultRunID() != first || added ||
		len(out) != 1 || out[0].IdempotencyKey != entry.DefaultKey(first) || out[0].RequestID != entry.RequestID ||
		len(usage) != 1 || usage[0].RunID != first || usage[0].PromptTokens != 8 {
		t.Fatalf("resume %q: added=%v out=%+v usage=%+v", resumed, added, out, usage)
	}
}

func TestMigrateOutboxAndLegacyMappings(t *testing.T) {
	path := filepath.Join(t.TempDir(), "migration.sqlite")
	s := openTestStore(t, path)
	run := initTestRun(t, s)
	entry := notification("old", 1)
	_, _, err := s.CommitMatterAndOutbox(run, nil, &entry, true)
	checkErr(t, err)
	_, err = s.db.Exec(`
		ALTER TABLE outbox DROP COLUMN request_id;
		DROP TABLE opaque_mappings;
		CREATE TABLE opaque_mappings (opaque_id TEXT PRIMARY KEY, kind TEXT, raw_value TEXT);
		INSERT INTO opaque_mappings VALUES ('ev#001', 'event', 'old-event');`)
	checkErr(t, err)
	for range 2 {
		db := openTestStore(t, path)
		rows, err := db.ListOutbox(run)
		checkErr(t, err)
		if len(rows) != 1 || rows[0].DeliveryID != "old" || rows[0].RequestID != "" {
			t.Fatalf("outbox after migration: %+v", rows)
		}
		value, ok, err := db.ResolveOpaqueMapping("legacy", "ev#001")
		checkErr(t, err)
		if !ok || value != "old-event" {
			t.Fatalf("legacy mapping: %q %v", value, ok)
		}
	}
}

func TestPendingKeysAndRevocationAreRunScoped(t *testing.T) {
	s := openTestStore(t, ":memory:")
	a, b := initTestRun(t, s), initTestRun(t, s)
	for _, run := range []string{a, b} {
		for _, id := range []string{"original", "retry"} {
			entry := notification(id, 1)
			entry.IdempotencyKey = "shared-key"
			inserted, revoked, err := s.CommitMatterAndOutbox(run, nil, &entry, true)
			checkErr(t, err)
			if inserted != (id == "original") || revoked != 0 {
				t.Fatalf("%s in %s: inserted=%v revoked=%d", id, run, inserted, revoked)
			}
		}
	}
	state := types.MatterState{Owner: "user", MatterKey: "task", Rev: 2}
	entry := notification("next", 2)
	inserted, revoked, err := s.CommitMatterAndOutbox(a, &state, &entry, true)
	checkErr(t, err)
	if !inserted || revoked != 1 {
		t.Fatalf("revision commit: inserted=%v revoked=%d", inserted, revoked)
	}
	for _, tc := range []struct {
		run       string
		rev, want int
	}{{a, 2, 0}, {b, 2, 1}, {b, 2, 0}, {a, 3, 1}} {
		got, err := s.RevokeStalePending(tc.run, "task", tc.rev)
		checkErr(t, err)
		if got != tc.want {
			t.Fatalf("revoking below %d: got %d, want %d", tc.rev, got, tc.want)
		}
	}
}

func TestCommitRollback(t *testing.T) {
	s := openTestStore(t, ":memory:")
	run := initTestRun(t, s)
	initial := notification("initial", 1)
	_, _, err := s.CommitMatterAndOutbox(run, nil, &initial, true)
	checkErr(t, err)
	_, err = s.db.Exec(`CREATE TRIGGER reject_delivery BEFORE INSERT ON outbox
		BEGIN SELECT RAISE(ABORT, 'test insert failure'); END`)
	checkErr(t, err)
	state := types.MatterState{MatterKey: "task", Owner: "user", Rev: 2}
	entry := notification("next", 2)
	if _, _, err := s.CommitMatterAndOutbox(run, &state, &entry, true); err == nil {
		t.Fatal("outbox insertion should have failed")
	}
	// Delivery would fail if either the new revision or revocation had survived.
	ok, reason, err := s.VerifyAndDeliver(run, "initial", 1, 1, types.RouteNotify, 10)
	checkErr(t, err)
	if !ok || reason != "delivered" {
		t.Fatalf("partial commit: %v %q", ok, reason)
	}
}

func TestVerifyAndDeliver(t *testing.T) {
	s := openTestStore(t, ":memory:")
	run := initTestRun(t, s)
	checkErr(t, s.SaveMatterRevision(run, types.MatterState{MatterKey: "task", Owner: "user", Scope: "work", Rev: 2}))
	deadline, past := int64(100), int64(99)
	for _, p := range []types.PolicyRule{
		{PolicyRev: 1, Owner: "user", Scope: "*"},
		{PolicyRev: 2, Owner: "user", Scope: "work", ExpiresAtMs: &deadline},
		{PolicyRev: 3, Owner: "user", Scope: "*", ExpiresAtMs: &past},
		{PolicyRev: 4, Owner: "user", Scope: "*", CreatedAtMs: 101},
		{PolicyRev: 5, Owner: "other", Scope: "*"},
		{PolicyRev: 6, Owner: "user", Scope: "other"},
	} {
		checkErr(t, s.SavePolicy(run, p))
	}
	verify := func(id string, latest, policy int, route types.ActionRoute, want string, delivered bool) {
		t.Helper()
		ok, reason, err := s.VerifyAndDeliver(run, id, latest, policy, route, 100)
		checkErr(t, err)
		if ok != delivered || reason != want {
			t.Fatalf("%s: got %v %s, want %v %s", id, ok, reason, delivered, want)
		}
	}
	verify("absent", 2, 2, types.RouteNotify, "missing", false)
	for _, tc := range []struct {
		id                  string
		rev, latest, policy int
		route               types.ActionRoute
		want                string
	}{
		{"stored", 1, 1, 2, types.RouteDigest, "stale_matter_rev"},
		{"caller", 2, 3, 2, types.RouteNotify, "stale_matter_rev"},
		{"downgrade", 2, 2, 2, types.RouteDigest, "policy_downgraded"},
		{"expired", 2, 2, 3, types.RouteNotify, "policy_expired"},
		{"future", 2, 2, 4, types.RouteNotify, "policy_expired"},
		{"owner", 2, 2, 5, types.RouteNotify, "policy_denied"},
		{"scope", 2, 2, 6, types.RouteNotify, "policy_denied"},
		{"unknown", 2, 2, 7, types.RouteNotify, "unknown_policy"},
		{"obsolete", 2, 2, 1, types.RouteNotify, "stale_policy_rev"},
	} {
		entry := notification(tc.id, tc.rev)
		entry.IdempotencyKey = tc.id
		_, _, err := s.CommitMatterAndOutbox(run, nil, &entry, true)
		checkErr(t, err)
		verify(tc.id, tc.latest, tc.policy, tc.route, tc.want, false)
		verify(tc.id, 2, 2, types.RouteNotify, "revoked", false)
	}
	enqueue := func(id string, want bool) {
		t.Helper()
		entry := notification(id, 2)
		entry.IdempotencyKey = id
		inserted, _, err := s.CommitMatterAndOutbox(run, nil, &entry, true)
		checkErr(t, err)
		if inserted != want {
			t.Fatalf("%s: inserted=%v", id, inserted)
		}
	}
	enqueue("winner", true)
	enqueue("retry", true)
	verify("winner", 2, 2, types.RouteNotify, "delivered", true)
	verify("winner", 2, 2, types.RouteNotify, "delivered", false)
	verify("retry", 2, 2, types.RouteNotify, "duplicate", false)
	enqueue("late", false)
	rows, err := s.ListOutbox(run)
	checkErr(t, err)
	for _, row := range rows {
		switch row.DeliveryID {
		case "winner":
			if row.PolicyRev != 2 || row.DeliveredMs == nil || *row.DeliveredMs != 100 {
				t.Fatalf("incorrect publication: %+v", row)
			}
		case "stored", "caller":
			if row.SupersededByRev == nil || *row.SupersededByRev != row.MatterRev+1 {
				t.Fatalf("incorrect supersession: %+v", row)
			}
		}
	}
}

func TestConcurrentRevisionDelivery(t *testing.T) {
	s := openTestStore(t, filepath.Join(t.TempDir(), "race.sqlite"))
	run := initTestRun(t, s)
	rule := types.PolicyRule{PolicyRev: 1, Owner: "user", Scope: "*", DefaultAction: types.RouteNotify}
	checkErr(t, s.SavePolicy(run, rule))
	pending := notification("pending", 1)
	_, _, err := s.CommitMatterAndOutbox(run, nil, &pending, true)
	checkErr(t, err)

	const last = 9
	var published [last + 1]atomic.Int32
	start, downgraded := make(chan struct{}), make(chan struct{})
	var wg sync.WaitGroup
	for worker := range 32 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			<-start
			for rev := 2; rev <= last; rev++ {
				// Compete on both identical retries and distinct keys for one logical notice.
				state := types.MatterState{Owner: "user", MatterKey: "task", Scope: "work", Rev: rev}
				entry := notification(fmt.Sprintf("%d-%d", rev, worker%4), rev)
				if worker%4 != 0 {
					entry.IdempotencyKey = entry.DeliveryID
				}
				if _, _, err := s.CommitMatterAndOutbox(run, &state, &entry, true); err != nil {
					t.Errorf("commit: %v", err)
				}
				policy, route := 1, types.RouteNotify
				if rev == last {
					// Hold the last delivery until a policy change has overtaken its draft.
					if worker == 0 {
						rule.PolicyRev, rule.DefaultAction = 2, types.RouteDigest
						if err := s.SavePolicy(run, rule); err != nil {
							t.Errorf("policy: %v", err)
						}
						close(downgraded)
					}
					<-downgraded
					if worker%2 == 0 {
						policy, route = 2, types.RouteDigest
					}
				}
				ok, _, err := s.VerifyAndDeliver(run, entry.DeliveryID, rev, policy, route, 100)
				if err != nil {
					t.Errorf("verify: %v", err)
				}
				if ok {
					published[rev].Add(1)
				}
			}
		}()
	}
	close(start)
	wg.Wait()

	rows, err := s.ListOutbox(run)
	checkErr(t, err)
	var delivered [last + 1]int32
	for _, row := range rows {
		if row.Status == "delivered" {
			delivered[row.MatterRev]++
		} else if row.Status != "revoked" || (row.MatterRev == 1 && row.SupersededByRev == nil) {
			t.Fatalf("expected revocation: %+v", row)
		}
	}
	for rev, count := range delivered {
		if count > 1 || published[rev].Load() != count {
			t.Fatalf("rev %d: persisted=%d published=%d", rev, count, published[rev].Load())
		}
	}
	if delivered[1] != 0 || delivered[2] != 1 || delivered[last] != 0 {
		t.Fatalf("unexpected deliveries by revision: %v", delivered)
	}
}
