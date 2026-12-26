package store

import (
	"path/filepath"
	"reflect"
	"slices"
	"testing"

	"github.com/xiaoxiaoniu1/modelscope51-personal-agent/go-daemon/internal/types"
)

func TestMattersAsOf(t *testing.T) {
	s := openTestStore(t, ":memory:")
	run, other := initTestRun(t, s), initTestRun(t, s)
	for _, signal := range []struct {
		run, owner, scope, ref string
		at                     int64
	}{
		{run, "u", "work", "visible", 10},
		{run, "u", "*", "", 4},
		{run, "u", "work", "later", 11},
		{run, "u", "home", "private", 1},
		{run, "other", "work", "foreign", 1},
		{other, "u", "work", "elsewhere", 1},
	} {
		_, err := s.RecordEventIfNew(signal.run, types.SignalEnvelope{
			EventID: "id-" + signal.ref, Owner: signal.owner, Scope: signal.scope,
			ReadyTimeMs: signal.at, EvidenceRef: signal.ref, Modality: types.ModalityText,
		})
		checkErr(t, err)
	}

	m := types.MatterState{
		MatterKey: "key", Owner: "u", Scope: "work", Rev: 2, UpdatedAtMs: 9,
		EvidenceRefs: []string{"private", "id-", "visible", "foreign", "later", "elsewhere"},
		HistoryTimes: []string{"early"}, HistoryLocations: []string{"north"},
		EntityTags: []string{"tag"}, AckCount: 4, Confidence: 0.25,
		Summary: "原记录 | 低置信新证据提及 位置 待核实",
	}
	checkErr(t, s.SaveMatterRevision(run, m))
	for _, x := range []types.MatterState{
		{MatterKey: "key", Owner: "u", Scope: "work", Rev: 1, UpdatedAtMs: 10},
		{MatterKey: "key", Owner: "u", Scope: "work", Rev: 3, UpdatedAtMs: 11},
		{MatterKey: "key", Owner: "u", Scope: "home", Rev: 4, UpdatedAtMs: 8},
		{MatterKey: "key", Owner: "other", Scope: "work", Rev: 5, UpdatedAtMs: 8},
		{MatterKey: "shared", Owner: "u", Scope: "*", Rev: 1, UpdatedAtMs: 1},
	} {
		checkErr(t, s.SaveMatterRevision(run, x))
	}
	m.Rev = 8
	checkErr(t, s.SaveMatterRevision(other, m))
	got, err := s.QueryMattersAsOf(run, "u", "work", 10)
	checkErr(t, err)
	m.Rev, m.Status, m.PendingConflict = 2, "active", "低置信新证据提及 位置 待核实"
	m.EvidenceRefs = []string{"id-", "visible"}
	if len(got) != 2 || !reflect.DeepEqual(got[0], m) || got[1].MatterKey != "shared" {
		t.Fatalf("unexpected visible state: %+v", got)
	}
	got, err = s.QueryMattersAsOf(run, "u", "*", 20)
	checkErr(t, err)
	if len(got) != 1 || got[0].MatterKey != "shared" {
		t.Fatalf("wildcard query exposed scoped data: %+v", got)
	}
}

func TestDigestSnapshot(t *testing.T) {
	s := openTestStore(t, ":memory:")
	run := initTestRun(t, s)
	deltas := []types.MatterDelta{
		{MatterKey: "x", Rev: 2, EventID: "first"}, {MatterKey: "y", Rev: 1},
		{MatterKey: "x", Rev: 2, EventID: "last"}, {MatterKey: "x", Rev: 1},
		{MatterKey: "x", Rev: 2, ChangeKind: types.ChangeCancelled},
		{MatterKey: "z", Rev: 1}, {MatterKey: "unknown"},
	}
	got := s.FilterValidDigestDeltas(run, deltas, map[string]types.MatterState{
		"x": {Rev: 2}, "y": {Rev: 1}, "z": {Rev: 1, Status: "cancelled"},
	})
	if !reflect.DeepEqual(got, []types.MatterDelta{deltas[2], deltas[1]}) {
		t.Fatalf("unexpected digest: %+v", got)
	}
}

func TestRunMetadataPoliciesAndAudit(t *testing.T) {
	s := openTestStore(t, ":memory:")
	a, b := initTestRun(t, s), initTestRun(t, s)
	meta := types.RunMetadata{RunID: a, TraceID: "trace", PolicyMode: "matter", Concurrency: 2,
		ModelID: "model", BackendKind: "test", GitCommit: "commit", DatasetHash: "hash",
		ConfigJSON: "{}", StartedAtISO: "start"}
	checkErr(t, s.SaveRunMetadata(meta))
	got, err := s.GetRunMetadata(a)
	checkErr(t, err)
	runs, err := s.ListAllRuns()
	checkErr(t, err)
	if got == nil || *got != meta || len(runs) != 2 || runs[0] != meta || runs[1].RunID != b || runs[1].TraceID != "" {
		t.Fatalf("metadata: %+v %+v", got, runs)
	}

	expiry := int64(13)
	checkErr(t, s.SavePolicy(a, types.PolicyRule{PolicyRev: 2, ExpiresAtMs: &expiry,
		Exceptions: []types.PolicyException{{KindPrefix: "topic.ast", RequiredPolarity: "success", Action: types.RouteNotify}}}))
	checkErr(t, s.SavePolicy(a, types.PolicyRule{PolicyRev: 1}))
	checkErr(t, s.SavePolicy(b, types.PolicyRule{PolicyRev: 2, Owner: "other"}))
	policies, err := s.ListPolicies(a)
	checkErr(t, err)
	if len(policies) != 2 || policies[0].PolicyRev != 1 || policies[1].IsActiveAt(14) ||
		len(policies[1].Exceptions) != 1 || policies[1].Exceptions[0].RequiredPolarity != "success" {
		t.Fatalf("policies: %+v", policies)
	}

	zero, rev := 0.0, 2
	for _, run := range []string{a, b} {
		checkErr(t, s.RecordOpaqueMapping(run, "ev#001", "event", run))
		checkErr(t, s.RecordDecision(run, "e", "gate", "pass", DecisionOpts{
			OpaqueEventID: "ev#001", Score: &zero, PolicyRev: &rev,
		}))
		value, ok, err := s.ResolveOpaqueMapping(run, "ev#001")
		checkErr(t, err)
		if !ok || value != run {
			t.Fatalf("mapping = %q, %v", value, ok)
		}
	}
	checkErr(t, s.RecordDecision(a, "e", "route", "digest", DecisionOpts{}))
	decisions, err := s.ListDecisions(a)
	checkErr(t, err)
	if len(decisions) != 2 || decisions[0].Seq != 1 || decisions[1].Seq != 2 ||
		decisions[0].Score == nil || *decisions[0].Score != 0 || decisions[1].Score != nil ||
		decisions[0].PolicyRev == nil || *decisions[0].PolicyRev != 2 || decisions[1].PolicyRev != nil {
		t.Fatalf("decisions: %+v", decisions)
	}
}

func TestUsageIncludesEveryAttempt(t *testing.T) {
	s := openTestStore(t, ":memory:")
	run := initTestRun(t, s)
	at := int64(0)
	preempted := types.UsageRecord{
		RunID: run, RequestID: "q", Attempt: 1, TraceID: "trace", ServerRequestID: "server",
		PromptTokens: 21, CompletionTokens: 1, CachedTokens: 8, Status: "preempted",
		UsageSource: "tokenizer_estimated", AbortRequestedMs: &at, StreamClosedMs: &at,
		SlotReleasedMs: &at, ExecStartedMs: &at, RecoveryAction: types.RecoveryResume,
	}
	resumed := types.UsageRecord{RequestID: "q", Attempt: 2, PromptTokens: 30, CachedTokens: 20,
		CompletionTokens: 12, FirstMeaningfulTokenMs: &at}
	for _, r := range []types.UsageRecord{resumed, preempted, resumed} {
		checkErr(t, s.RecordUsage(run, r))
	}
	got, err := s.ListUsage(run)
	checkErr(t, err)
	resumed.RunID = run
	if !reflect.DeepEqual(got, []types.UsageRecord{preempted, resumed.WithDefaults()}) ||
		got[0].TotalTokens()+got[1].TotalTokens() != 64 || got[1].UncachedPromptTokens() != 10 {
		t.Fatalf("ledger: %+v", got)
	}
}

func TestIndependentWritersPublishOnce(t *testing.T) {
	path := filepath.Join(t.TempDir(), "shared.sqlite")
	writers := []*Store{openTestStore(t, path), openTestStore(t, path)}
	run := initTestRun(t, writers[0])
	start := make(chan struct{})
	results := make(chan string, len(writers))
	for i, writer := range writers {
		entry := notification([]string{"a", "b"}[i], 2)
		entry.IdempotencyKey = entry.DeliveryID
		_, _, err := writer.CommitMatterAndOutbox(run, nil, &entry, true)
		checkErr(t, err)
		go func() {
			<-start
			_, reason, err := writer.VerifyAndDeliver(run, entry.DeliveryID, 2, 1, types.RouteNotify, 1)
			if err != nil {
				t.Error(err)
			}
			results <- reason
		}()
	}
	close(start)
	reasons := []string{<-results, <-results}
	slices.Sort(reasons)
	if !slices.Equal(reasons, []string{"delivered", "duplicate"}) {
		t.Fatalf("concurrent outcomes: %v", reasons)
	}
	found, err := writers[0].HasDeliveredNotify(run, "task", 2)
	checkErr(t, err)
	earlier, err := writers[1].HasDeliveredEarlierRev(run, "task", 3)
	checkErr(t, err)
	if !found || !earlier {
		t.Fatal("missing notification history")
	}
}
