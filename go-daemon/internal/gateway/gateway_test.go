package gateway

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/xiaoxiaoniu1/modelscope51-personal-agent/go-daemon/internal/policy"
	"github.com/xiaoxiaoniu1/modelscope51-personal-agent/go-daemon/internal/store"
	"github.com/xiaoxiaoniu1/modelscope51-personal-agent/go-daemon/internal/types"
)

func TestEstimator(t *testing.T) {
	for text, want := range map[string]int{"": 1, "字": 4, "中文abc😀": 4, "叙述内容abcdefg😀": 7, "abcdefghijklmnopqr": 5} {
		if got := EstimateTokens(text); got != want {
			t.Errorf("%q: %d want %d", text, got, want)
		}
	}
	e := NewOnlineLatencyEstimator()
	if got := e.PredictMs(100, 10); got != 220 {
		t.Fatal(got)
	}
	u := types.UsageRecord{PromptTokens: 200, CachedTokens: 100, FirstTokenMs: 100, DoneMs: 300, CompletionTokens: 10}
	e.Observe(u, 0)
	if got := e.PredictMs(100, 10); got != 248 {
		t.Fatal(got)
	}
	for i := 0; i < 24; i++ {
		e.Observe(u, 200)
	}
	if got := e.RollingUtilization(3300, 2, 2, 3000); got != 0.62 {
		t.Fatal(got)
	}
	if got := e.RollingUtilization(3301, 2, 2, 3000); got != 0.22 {
		t.Fatal(got)
	}
	if got := e.RollingUtilization(3300, 1, 20, 3000); got != 2 {
		t.Fatal(got)
	}
}

type probeBackend struct {
	interrupts   int
	started      chan int
	partial      string
	cache        int
	continuation bool
}

func (p *probeBackend) BackendCapabilities() types.BackendCapabilities {
	return types.BackendCapabilities{SupportsStreamAbort: true, SupportsContinueFinalMessage: p.continuation}
}

func (p *probeBackend) Generate(ctx context.Context, r GenerationRequest, submitted int64, now func() int64,
	abort <-chan struct{}, prefix string, attempt int) (GenerationResult, error) {
	u := types.UsageRecord{SubmittedMs: submitted, FirstTokenMs: now(), Lane: r.Lane, Purpose: r.Purpose, Status: "ok",
		PromptTokens: 20, CompletionTokens: 3, UsageSource: "mock_simulated"}
	if r.Lane == "background" && attempt <= p.interrupts {
		p.started <- attempt
		select {
		case <-ctx.Done():
			u.DoneMs = now()
			return GenerationResult{Usage: u}, ctx.Err()
		case <-abort:
			t := now()
			u.Status, u.AbortRequestedMs, u.DoneMs = "preempted", &t, now()
			u.StreamClosedMs = &u.DoneMs
			return GenerationResult{}, &PreemptedStreamError{PartialText: p.partial, PartialUsage: u}
		}
	}
	if prefix != "" {
		u.CachedTokens = p.cache
		u.Status = "resumed_ok"
	}
	u.DoneMs = now()
	return GenerationResult{Text: prefix + r.SystemPrompt + r.UserPrompt, Usage: u}, nil
}

func testGateway(t *testing.T, b Backend, cfg Config) (*PriorityModelGateway, context.Context) {
	t.Helper()
	db, err := store.Open(":memory:")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { db.Close() })
	cfg.RunID, err = db.InitRun("", "fresh")
	if err != nil {
		t.Fatal(err)
	}
	cfg.Concurrency = 1
	var clock atomic.Int64
	cfg.NowMs = func() int64 { return clock.Add(1) }
	g, err := NewPriorityModelGateway(b, db, cfg)
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	t.Cleanup(cancel)
	return g, ctx
}

func runWithChat(t *testing.T, g *PriorityModelGateway, ctx context.Context, req GenerationRequest) GenerationResult {
	t.Helper()
	p := g.backend.(*probeBackend)
	done := make(chan struct{})
	var res GenerationResult
	var err error
	go func() { defer close(done); res, err = g.Execute(ctx, req) }()
	for i := 1; i <= p.interrupts; i++ {
		select {
		case n := <-p.started:
			if n != i {
				t.Fatalf("unexpected attempt %d", n)
			}
		case <-ctx.Done():
			t.Fatal("background call did not start")
		}
		chat := DefaultRequest()
		chat.RequestID, chat.Lane, chat.Purpose = fmt.Sprintf("chat-%d", i), "foreground", "chat_qa"
		if _, err := g.Execute(ctx, chat); err != nil {
			t.Fatal(err)
		}
	}
	<-done
	if err != nil {
		t.Fatal(err)
	}
	return res
}

func TestChatRecovery(t *testing.T) {
	for _, tc := range []struct {
		name         string
		action, want types.RecoveryAction
	}{
		{"resume", "resume", "resume"}, {"restart", "restart", "restart"}, {"discard", "discard", "discard"},
		{"reroute", "reroute", "reroute"}, {"correct", "correct", "correct"}, {"schema", "resume", "restart"},
		{"unsupported", "resume", "restart"}, {"disabled", "resume", "restart"}, {"empty", "resume", "restart"},
		{"miss", "resume", "resume"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			b := &probeBackend{interrupts: 1, started: make(chan int), partial: "prefix", cache: 12, continuation: tc.name != "unsupported"}
			if tc.name == "miss" {
				b.cache = 0
			}
			if tc.name == "empty" {
				b.partial = "  "
			}
			g, ctx := testGateway(t, b, Config{})
			req := DefaultRequest()
			req.RequestID, req.UserPrompt = "work", "old"
			if tc.name == "schema" {
				req.JSONSchema = map[string]any{}
			}
			if tc.name == "disabled" {
				req.AllowPrefixResume = false
			}
			req.Validator = func(r GenerationRequest, partial string, now int64) types.RecoveryDecision {
				if partial != b.partial || now == 0 {
					t.Errorf("unexpected validation %q at %d", partial, now)
				}
				d := types.RecoveryDecision{Action: tc.action}
				if tc.action == "restart" || tc.action == "correct" {
					d.UpdatedSystemPrompt, d.UpdatedUserPrompt = "new-", "value"
				}
				return d
			}
			res := runWithChat(t, g, ctx, req)
			s := g.Snapshot()
			if res.RecoveryAction != tc.want || res.PreemptCount != 1 || s.Stats.PreemptionsTriggered != 1 || s.ActiveTotal != 0 {
				t.Fatal(res, s)
			}
			rows, err := g.store.ListUsage(g.cfg.RunID)
			if err != nil || len(rows) < 2 {
				t.Fatal(rows, err)
			}
			first := rows[0]
			if first.Status != "preempted" || first.Attempt != 1 || rows[1].Lane != "foreground" ||
				*first.ExecStartedMs > *first.AbortRequestedMs || *first.AbortRequestedMs > *first.StreamClosedMs ||
				*first.StreamClosedMs > *first.SlotReleasedMs || *first.SlotReleasedMs > *rows[1].ExecStartedMs {
				t.Fatal(rows)
			}
			if tc.want == "discard" || tc.want == "reroute" {
				if !res.DiscardedOrRerouted || len(rows) != 2 || res.Usage.Status != "preempted" ||
					(tc.want == "discard" && s.Stats.DiscardsCompleted != 1) || (tc.want == "reroute" && s.Stats.ReroutesCompleted != 1) {
					t.Fatal(res, rows, s)
				}
				return
			}
			if len(rows) != 3 || rows[2].RecoveryAction != tc.want || rows[2].Attempt != 2 || rows[2].TotalTokens() != 23 {
				t.Fatal(rows)
			}
			if tc.want == "resume" {
				if !res.WasPreemptedAndResumed || res.Text != "prefixold" || s.Stats.ResumesCompleted != 1 ||
					s.Stats.TotalCachedTokens != b.cache || s.Stats.CachedTokensOnResume != b.cache ||
					(s.Stats.CacheMissFallbacks == 1) != (b.cache == 0) {
					t.Fatal(res, s)
				}
			} else {
				want := "old"
				if tc.action != "resume" {
					want = "new-value"
				}
				if res.Text != want || s.Stats.RestartsCompleted != 1 || (s.Stats.CorrectionsTriggered == 1) != (tc.want == "correct") {
					t.Fatal(res, s)
				}
			}
		})
	}
}

func TestIncompleteAndCancelledAttempts(t *testing.T) {
	b := &probeBackend{interrupts: 2, started: make(chan int)}
	g, ctx := testGateway(t, b, Config{MaxPreemptAttempts: 1})
	req := DefaultRequest()
	req.RequestID = "work"
	res := runWithChat(t, g, ctx, req)
	if !res.Incomplete || res.Usage.Status != "incomplete_aborted" || res.PreemptCount != 2 || g.Snapshot().Stats.IncompleteAborts != 1 {
		t.Fatal(res)
	}
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	req.RequestID = "cancel"
	done := make(chan error, 1)
	go func() { _, err := g.Execute(ctx, req); done <- err }()
	select {
	case <-b.started:
		cancel()
	case <-ctx.Done():
		t.Fatal(ctx.Err())
	}
	if err := <-done; !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	rows, err := g.store.ListUsage(g.cfg.RunID)
	if err != nil || len(rows) != 5 || rows[4].Status != "cancelled" || rows[4].SlotReleasedMs == nil || rows[4].TotalTokens() != 23 {
		t.Fatal(rows, err)
	}
}

func TestSlotEntryActions(t *testing.T) {
	g, ctx := testGateway(t, &probeBackend{}, Config{EnableSlotEntryFreshness: true})
	for i, action := range []types.RecoveryAction{"discard", "reroute", "restart", "correct", "resume"} {
		req := DefaultRequest()
		req.RequestID, req.UserPrompt = string(action), "old"
		req.Validator = func(r GenerationRequest, partial string, now int64) types.RecoveryDecision {
			if partial != "" {
				t.Fatal("unexpected prefix")
			}
			return types.RecoveryDecision{Action: action, UpdatedUserPrompt: "rebuilt"}
		}
		res, err := g.Execute(ctx, req)
		if err != nil {
			t.Fatal(err)
		}
		if i < 2 {
			if !res.DiscardedOrRerouted || res.Usage.Status != "skipped_before_exec" || res.Usage.Attempt != 0 || res.Usage.TotalTokens() != 0 {
				t.Fatal(res)
			}
		} else if res.Usage.Attempt != 1 || (action == "resume" && (res.Text != "old" || res.RecoveryAction != "none")) ||
			(action != "resume" && res.Text != "rebuilt") {
			t.Fatal(res)
		}
	}
	s := g.Snapshot().Stats
	rows, err := g.store.ListUsage(g.cfg.RunID)
	if err != nil || len(rows) != 3 || s.SlotEntryDiscards != 1 || s.SlotEntryReroutes != 1 || s.SlotEntryRebuilds != 2 || s.CorrectionsTriggered != 1 || s.RestartsCompleted != 0 {
		t.Fatal(rows, err, s)
	}
}

func TestNativeMatterAndDigest(t *testing.T) {
	rule := types.PolicyRule{PolicyRev: 1, DefaultAction: types.RouteNotify}
	g, ctx := testGateway(t, &probeBackend{}, Config{Policy: policy.NewEngine(&rule), EnableSlotEntryFreshness: true})
	id := g.cfg.RunID
	m := types.MatterState{MatterKey: "task", Rev: 2, Title: "复核", Summary: "更新 private.png", Location: "东楼",
		EvidenceRefs: []string{"/local/private.png"}}
	if err := g.store.SaveMatterRevision(id, m); err != nil {
		t.Fatal(err)
	}
	one := 1
	req := DefaultRequest()
	req.RequestID, req.ValidateAgainstStore, req.UserPrompt = "first", true, "stale"
	req.BoundMatterKey, req.BoundMatterRev, req.BoundPolicyRev = m.MatterKey, &one, &one
	check := func(action types.RecoveryAction) GenerationResult {
		t.Helper()
		res, err := g.Execute(ctx, req)
		if err != nil || res.RecoveryAction != action {
			t.Fatalf("want %s got %+v %v", action, res, err)
		}
		return res
	}
	res := check("restart")
	if strings.Contains(res.Text, "private") || !strings.Contains(res.Text, "ref#001") || !strings.Contains(res.Text, m.Location) ||
		*res.BoundMatterRev != 2 || res.Delta.Rev != 2 {
		t.Fatal(res)
	}
	req.RequestID = "competitor"
	check("discard")
	e := types.OutboxEntry{DeliveryID: "sent", MatterKey: m.MatterKey, MatterRev: m.Rev, Status: "delivered", Route: types.RouteNotify}
	if _, _, err := g.store.CommitMatterAndOutbox(id, nil, &e, true); err != nil {
		t.Fatal(err)
	}
	req.RequestID = "first"
	check("discard")
	m.Rev = 3
	if err := g.store.SaveMatterRevision(id, m); err != nil {
		t.Fatal(err)
	}
	req.RequestID = "correct"
	if res := check("correct"); !strings.Contains(res.Text, "[更正]") {
		t.Fatal(res)
	}
	m.Rev = 4
	if err := g.store.SaveMatterRevision(id, m); err != nil {
		t.Fatal(err)
	}
	req.RequestID = "move"
	if err := g.SavePolicy(types.PolicyRule{PolicyRev: 2, DefaultAction: types.RouteDigest}); err != nil {
		t.Fatal(err)
	}
	check("reroute")
	req.RequestID, req.BoundMatterKey = "digest", "digest:batch"
	req.DigestItems = []types.MatterDelta{
		{MatterKey: "task", Rev: 2, NewSummary: "sent"}, {MatterKey: "task", Rev: 3, NewSummary: "stale"},
		{MatterKey: "task", Rev: 4, EventID: "raw-id", NewSummary: "raw-id 复核", EvidenceRef: "/local/private.png"},
		{MatterKey: "thread:post", Rev: 1, EventID: "other", NewSummary: "保留"},
	}
	res = check("restart")
	if len(res.DigestItems) != 2 || *res.BoundPolicyRev != 2 || !strings.Contains(res.Text, "ev#") ||
		!strings.Contains(res.Text, "保留") || strings.Contains(res.Text, "stale") || strings.Contains(res.Text, "raw-id") || strings.Contains(res.Text, "private") {
		t.Fatal(res)
	}
	if err := g.SavePolicy(types.PolicyRule{PolicyRev: 3, DefaultAction: types.RouteSilentRecord}); err != nil {
		t.Fatal(err)
	}
	check("discard")
	expired := int64(0)
	req.HardExpiresAtMs = &expired
	req.Validator = func(GenerationRequest, string, int64) types.RecoveryDecision {
		t.Fatal("hard expiry must win")
		return types.RecoveryDecision{}
	}
	check("discard")
}

func TestStoreRecheckAfterPreemption(t *testing.T) {
	b := &probeBackend{interrupts: 1, started: make(chan int), partial: "stale prefix", continuation: true}
	g, ctx := testGateway(t, b, Config{EnableSlotEntryFreshness: true})
	m := types.MatterState{MatterKey: "meeting:training", Rev: 1, Title: "培训", Summary: "旧安排"}
	if err := g.store.SaveMatterRevision(g.cfg.RunID, m); err != nil {
		t.Fatal(err)
	}
	req := DefaultRequest()
	one := 1
	req.RequestID, req.BoundMatterKey, req.BoundMatterRev = "notice", m.MatterKey, &one
	req.ValidateAgainstStore, req.UserPrompt = true, "old"
	var res GenerationResult
	var err error
	done := make(chan struct{})
	go func() { defer close(done); res, err = g.Execute(ctx, req) }()
	select {
	case <-b.started:
	case <-ctx.Done():
		t.Fatal(ctx.Err())
	}
	m.Rev, m.Summary = 2, "改到下午"
	m.EvidenceRefs = []string{"local/observation.jpg"}
	if err := g.store.SaveMatterRevision(g.cfg.RunID, m); err != nil {
		t.Fatal(err)
	}
	chat := DefaultRequest()
	chat.RequestID, chat.Lane = "question", "foreground"
	if _, err := g.Execute(ctx, chat); err != nil {
		t.Fatal(err)
	}
	<-done
	if err != nil || res.RecoveryAction != "restart" || res.WasPreemptedAndResumed || *res.BoundMatterRev != 2 ||
		strings.Contains(res.Text, "stale") || !strings.Contains(res.Text, m.Summary) || !strings.Contains(res.Text, "ref#") {
		t.Fatal(res, err)
	}
	if s := g.Snapshot().Stats; s.RestartsCompleted != 1 || s.SlotEntryRebuilds != 0 {
		t.Fatal(s)
	}
}

func TestAliasesAndRepeatedRequest(t *testing.T) {
	g, ctx := testGateway(t, &probeBackend{}, Config{EnableSlotEntryFreshness: true})
	req := DefaultRequest()
	req.RequestID = "notification"
	req.Validator = func(GenerationRequest, string, int64) types.RecoveryDecision {
		if _, err := g.store.RecordEventIfNew(g.cfg.RunID, types.SignalEnvelope{EventID: "private-event", EvidenceRef: "private/observation.png"}); err != nil {
			t.Fatal(err)
		}
		return types.RecoveryDecision{Action: "restart", UpdatedUserPrompt: "private-event observation.png"}
	}
	for i := 1; i <= 2; i++ {
		res, err := g.Execute(ctx, req)
		if err != nil || res.Text != "ev#001 ref#001" || res.Usage.Attempt != i {
			t.Fatal(res, err)
		}
	}
	rows, err := g.store.ListUsage(g.cfg.RunID)
	if err != nil || len(rows) != 2 {
		t.Fatal(rows, err)
	}
}
