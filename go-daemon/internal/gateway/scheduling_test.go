package gateway

import (
	"context"
	"errors"
	"runtime"
	"sync/atomic"
	"testing"
	"time"

	"github.com/xiaoxiaoniu1/modelscope51-personal-agent/go-daemon/internal/store"
	"github.com/xiaoxiaoniu1/modelscope51-personal-agent/go-daemon/internal/types"
)

type scheduledCall struct {
	id     string
	finish chan struct{}
}
type schedulingBackend chan scheduledCall

func (b schedulingBackend) Generate(ctx context.Context, r GenerationRequest, submitted int64, now func() int64,
	abort <-chan struct{}, _ string, _ int) (GenerationResult, error) {
	c := scheduledCall{r.RequestID, make(chan struct{})}
	b <- c
	u := types.UsageRecord{Lane: r.Lane, SubmittedMs: submitted, FirstTokenMs: now(), UsageSource: "mock_simulated"}
	select {
	case <-ctx.Done():
		return GenerationResult{}, ctx.Err()
	case <-abort:
		u.DoneMs, u.Status = now(), "preempted"
		return GenerationResult{}, &PreemptedStreamError{PartialUsage: u}
	case <-c.finish:
		u.DoneMs, u.Status = now(), "ok"
		return GenerationResult{Usage: u}, nil
	}
}

type schedulingTrial struct {
	*PriorityModelGateway
	t       *testing.T
	ctx     context.Context
	clock   atomic.Int64
	calls   schedulingBackend
	results map[string]chan error
}

func newSchedulingTrial(t *testing.T, cfg Config) *schedulingTrial {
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
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	t.Cleanup(cancel)
	h := &schedulingTrial{t: t, ctx: ctx, calls: make(schedulingBackend, 2), results: make(map[string]chan error)}
	cfg.NowMs = h.clock.Load
	h.PriorityModelGateway, err = NewPriorityModelGateway(h.calls, db, cfg)
	if err != nil {
		t.Fatal(err)
	}
	return h
}

func (h *schedulingTrial) submit(id string, rank int, slack int64) context.CancelFunc {
	r := DefaultRequest()
	r.RequestID, r.BatchID, r.PriorityRank, r.SlackMs = id, id, rank, slack
	if rank == 0 {
		r.Lane = "foreground"
	}
	ctx, cancel := context.WithCancel(h.ctx)
	h.t.Cleanup(cancel)
	done := make(chan error, 1)
	h.results[id] = done
	go func() { _, err := h.Execute(ctx, r); done <- err }()
	return cancel
}

// Observe the heap under lock so enqueue order never depends on sleep duration.
func (h *schedulingTrial) queued(n int) {
	h.t.Helper()
	for {
		h.mu.Lock()
		count := len(h.queue)
		h.mu.Unlock()
		if count == n {
			return
		}
		if h.ctx.Err() != nil {
			h.t.Fatalf("got %d queued, want %d", count, n)
		}
		runtime.Gosched()
	}
}

func (h *schedulingTrial) entered(id string) func() {
	h.t.Helper()
	select {
	case c := <-h.calls:
		if c.id != id {
			h.t.Fatalf("admitted %q, want %q", c.id, id)
		}
		return func() {
			close(c.finish)
			if err := <-h.results[id]; err != nil {
				h.t.Fatal(err)
			}
		}
	case <-h.ctx.Done():
		h.t.Fatalf("waiting for %q, snapshot %+v", id, h.Snapshot())
		return nil
	}
}

func TestSchedulingBoostLeases(t *testing.T) {
	h := newSchedulingTrial(t, Config{Concurrency: 1})
	h.submit("running", 2, 0)
	h.entered("running")
	h.submit("ahead", 1, 0)
	h.queued(1)
	h.submit("dependency", 3, 0)
	h.queued(2)
	a := h.AcquireBoost([]string{"dependency"})
	b := h.AcquireBoost([]string{"dependency"})
	h.entered("dependency")
	h.queued(2)
	h.ReleaseBoost(a)
	h.submit("chat", 0, 0)
	h.queued(3)
	if got := h.Snapshot().Stats.PreemptionsTriggered; got != 1 {
		t.Fatalf("remaining lease failed to protect active dependency, preemptions=%d", got)
	}

	h.ReleaseBoost(b)
	h.submit("chat2", 0, 1)
	h.entered("chat")()
	h.entered("chat2")()
	for _, id := range []string{"ahead", "running", "dependency"} {
		h.entered(id)()
	}
	if s := h.Snapshot().Stats; s.PreemptionsTriggered != 2 || s.RestartsCompleted != 2 {
		t.Fatalf("expected two independent preemptions and retries, got %+v", s)
	}
}

func TestSchedulingAgeSlackAndCancellation(t *testing.T) {
	h := newSchedulingTrial(t, Config{Concurrency: 1, MaxBgWaitMs: 100, PreemptMode: "none"})
	h.submit("running", 2, 0)
	finish := h.entered("running")
	cancel := h.submit("cancel", 1, 0)
	h.queued(1)
	cancel()
	if err := <-h.results["cancel"]; !errors.Is(err, context.Canceled) {
		t.Fatalf("cancel returned %v", err)
	}
	if s := h.Snapshot(); s.ActiveTotal != 1 || s.QueuedBg != 0 {
		t.Fatalf("cancel leaked a waiter %+v", s)
	}
	h.submit("oldest", 5, 1000)
	h.queued(1)
	h.submit("old", 3, 0)
	h.queued(2)
	h.clock.Store(100)
	h.submit("loose", 1, 500)
	h.queued(3)
	h.submit("tight", 1, 50)
	h.submit("chat", 0, 0)
	h.queued(5)
	finish()
	for _, id := range []string{"chat", "oldest", "old", "tight", "loose"} {
		h.entered(id)()
	}
	rows, err := h.store.ListUsage(h.cfg.RunID)
	if err != nil || len(rows) != 6 {
		t.Fatalf("expected only executed calls in ledger, got %d rows, err=%v", len(rows), err)
	}
}

func TestSchedulingReservedSlot(t *testing.T) {
	for _, mode := range []string{"matter", "direct"} {
		t.Run(mode, func(t *testing.T) {
			h := newSchedulingTrial(t, Config{Concurrency: 2, ReserveForegroundSlot: true, PolicyMode: mode})
			h.submit("first", 1, 0)
			first := h.entered("first")
			h.submit("second", 1, 0)
			if mode == "matter" {
				h.queued(1)
				h.submit("chat", 0, 0)
				h.entered("chat")()
				h.queued(1)
				lease := h.AcquireBoost([]string{"second"})
				defer h.ReleaseBoost(lease)
			}
			second := h.entered("second")
			if s := h.Snapshot(); s.ActiveTotal != 2 || s.Stats.PreemptionsTriggered != 0 {
				t.Fatalf("unexpected dual slot state %+v", s)
			}
			second()
			first()
		})
	}
}

// Even an extraction with base rank zero only becomes a chat dependency
// when the lease is acquired.
func TestSchedulingBoostForUrgentExtraction(t *testing.T) {
	h := newSchedulingTrial(t, Config{Concurrency: 1})
	h.submit("running", 2, 0)
	h.entered("running")
	req := DefaultRequest()
	req.RequestID, req.BatchID, req.PriorityRank = "extraction", "batch", 0
	done := make(chan error, 1)
	h.results[req.RequestID] = done
	go func() { _, err := h.Execute(h.ctx, req); done <- err }()
	h.queued(1)
	id := h.AcquireBoost([]string{"batch"})
	h.entered("extraction")()
	h.ReleaseBoost(id)
	h.entered("running")()
	if s := h.Snapshot(); s.Stats.PreemptionsTriggered != 1 {
		t.Fatal(s)
	}
}
