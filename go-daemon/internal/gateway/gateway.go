package gateway

import (
	"cmp"
	"container/heap"
	"context"
	"errors"
	"fmt"
	"slices"
	"sync"
	"time"

	"github.com/xiaoxiaoniu1/modelscope51-personal-agent/go-daemon/internal/policy"
	"github.com/xiaoxiaoniu1/modelscope51-personal-agent/go-daemon/internal/store"
	"github.com/xiaoxiaoniu1/modelscope51-personal-agent/go-daemon/internal/types"
)

type Config struct {
	RunID, PolicyMode, PreemptMode                  string
	Concurrency, MaxPreemptAttempts                 int
	ReserveForegroundSlot, EnableSlotEntryFreshness bool
	MaxBgWaitMs                                     int64
	Policy                                          *policy.Engine
	NowMs                                           func() int64
}

func (c Config) Validate() error {
	if c.Concurrency < 1 || c.MaxBgWaitMs < 0 || c.MaxPreemptAttempts < 0 {
		return errors.New("invalid concurrency, maximum background wait or preemption limit")
	}
	switch c.PreemptMode {
	case "", "none", "abort_restart", "prefix_resume", "version_aware_resume":
		return nil
	}
	return fmt.Errorf("invalid preempt_mode %q", c.PreemptMode)
}

type Snapshot struct {
	Utilization float64                      `json:"utilization"`
	ActiveTotal int                          `json:"active_total"`
	QueuedBg    int                          `json:"queued_bg"`
	QueuedTotal int                          `json:"queued_total"`
	Stats       types.GatewayPreemptionStats `json:"stats"`
}

type waiter struct {
	lane, batchID           string
	baseRank, effectiveRank int
	slackMs, enqueuedMs     int64
	seq                     uint64
	aged, preemptible       bool
	ready                   chan struct{}
	abort                   chan struct{}
}

type waitHeap []*waiter

func (h waitHeap) Len() int      { return len(h) }
func (h waitHeap) Swap(i, j int) { h[i], h[j] = h[j], h[i] }
func (h waitHeap) Less(i, j int) bool {
	a, b := h[i], h[j]
	if (a.effectiveRank == 0) != (b.effectiveRank == 0) {
		return a.effectiveRank == 0
	}
	if a.aged != b.aged {
		return a.aged
	}
	if !a.aged {
		if a.effectiveRank != b.effectiveRank {
			return a.effectiveRank < b.effectiveRank
		}
		if a.slackMs != b.slackMs {
			return a.slackMs < b.slackMs
		}
	}
	return a.seq < b.seq
}
func (h *waitHeap) Push(x any) { *h = append(*h, x.(*waiter)) }
func (h *waitHeap) Pop() any {
	n := len(*h) - 1
	w := (*h)[n]
	(*h)[n] = nil
	*h = (*h)[:n]
	return w
}

type PriorityModelGateway struct {
	backend   Backend
	caps      types.BackendCapabilities
	store     *store.Store
	cfg       Config
	estimator *OnlineLatencyEstimator

	mu                           sync.Mutex
	queue                        waitHeap
	active                       []*waiter
	activeBg, maxBackgroundSlots int
	sequence                     uint64
	leases                       map[string][]string
	boosts                       map[string]int
	inFlight                     map[string]bool
	stats                        types.GatewayPreemptionStats

	// Keep policy, state reads and ownership changes serialized without
	// blocking queue operations on SQLite or caller-supplied validators.
	stateMu         sync.Mutex
	dispatchedOwner map[string]ownerClaim
}

func ModelName(b Backend) string {
	if m, ok := b.(interface{ ModelName() string }); ok {
		return m.ModelName()
	}
	return ""
}

func NewPriorityModelGateway(b Backend, s *store.Store, cfg Config) (*PriorityModelGateway, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	if cfg.RunID == "" || b == nil || s == nil {
		return nil, errors.New("gateway requires run_id, backend and store")
	}
	cfg.PreemptMode = cmp.Or(cfg.PreemptMode, "version_aware_resume")
	cfg.MaxPreemptAttempts = cmp.Or(cfg.MaxPreemptAttempts, 3)
	cfg.MaxBgWaitMs = cmp.Or(cfg.MaxBgWaitMs, 10000)
	if cfg.Policy == nil {
		cfg.Policy = policy.NewEngine()
	}
	if cfg.NowMs == nil {
		start := time.Now()
		speed := 1.0
		if mock, ok := b.(*MockBackend); ok {
			speed = mock.Speedup
		}
		cfg.NowMs = func() int64 { return int64(float64(time.Since(start)) / float64(time.Millisecond) * speed) }
	}
	caps := types.BackendCapabilities{SupportsStreamAbort: true}
	if spec, ok := b.(interface {
		BackendCapabilities() types.BackendCapabilities
	}); ok {
		caps = spec.BackendCapabilities()
	}
	limit := cfg.Concurrency
	if cfg.ReserveForegroundSlot && limit >= 2 && cfg.PolicyMode != "direct" {
		limit--
	}
	return &PriorityModelGateway{
		backend: b, store: s, cfg: cfg, caps: caps, estimator: NewOnlineLatencyEstimator(), maxBackgroundSlots: limit,
		leases: make(map[string][]string), boosts: make(map[string]int), inFlight: make(map[string]bool),
		dispatchedOwner: make(map[string]ownerClaim),
	}, nil
}

func (g *PriorityModelGateway) Capabilities() types.BackendCapabilities { return g.caps }

func (g *PriorityModelGateway) Configure(mode string, freshness *bool, maxBackgroundSlots *int, maxBgWaitMs *int64) error {
	g.mu.Lock()
	defer g.mu.Unlock()
	next := g.cfg
	if mode != "" {
		next.PreemptMode = mode
	}
	if maxBgWaitMs != nil {
		next.MaxBgWaitMs = *maxBgWaitMs
	}
	if err := next.Validate(); err != nil {
		return err
	}
	if maxBackgroundSlots != nil {
		if *maxBackgroundSlots < 1 || *maxBackgroundSlots > g.cfg.Concurrency {
			return errors.New("max_background_slots outside concurrency limit")
		}
		g.maxBackgroundSlots = *maxBackgroundSlots
	}
	g.cfg.PreemptMode = next.PreemptMode
	g.cfg.MaxBgWaitMs = next.MaxBgWaitMs
	if freshness != nil {
		g.cfg.EnableSlotEntryFreshness = *freshness
	}
	if len(g.queue) > 0 {
		g.wake()
	}
	return nil
}

func (g *PriorityModelGateway) Snapshot() Snapshot {
	g.mu.Lock()
	defer g.mu.Unlock()
	queued := 0
	for _, w := range g.queue {
		if w.lane == "background" {
			queued++
		}
	}
	rho := g.estimator.RollingUtilization(g.cfg.NowMs(), g.cfg.Concurrency, queued+g.activeBg, 3000)
	return Snapshot{rho, len(g.active), queued, len(g.queue), g.stats}
}

func (g *PriorityModelGateway) CurrentUtilization() float64 { return g.Snapshot().Utilization }

// A lease covers future slices and retries as well as already admitted work.
func (g *PriorityModelGateway) AcquireBoost(batchIDs []string) string {
	g.mu.Lock()
	defer g.mu.Unlock()
	g.sequence++
	id := fmt.Sprintf("%s/lease-%d", g.cfg.RunID, g.sequence)
	g.leases[id] = slices.Clone(batchIDs)
	newlyBoosted := make(map[string]bool)
	for _, batch := range batchIDs {
		if batch != "" {
			if g.boosts[batch] == 0 {
				newlyBoosted[batch] = true
			}
			g.boosts[batch]++
		}
	}
	for _, w := range g.active {
		g.setRank(w)
	}
	for _, w := range g.queue {
		// Urgent extraction can already have base rank zero before a chat
		// depends on it. The new lease must still preempt unrelated work.
		if newlyBoosted[w.batchID] {
			g.preemptBackground(0)
		}
	}
	g.wake()
	return id
}

func (g *PriorityModelGateway) ReleaseBoost(id string) {
	g.mu.Lock()
	defer g.mu.Unlock()
	for _, batch := range g.leases[id] {
		if g.boosts[batch] <= 1 {
			delete(g.boosts, batch)
		} else {
			g.boosts[batch]--
		}
	}
	delete(g.leases, id)
	for _, w := range g.active {
		g.setRank(w)
	}
	g.wake()
}

func (g *PriorityModelGateway) setRank(w *waiter) {
	w.effectiveRank = w.baseRank
	if g.boosts[w.batchID] > 0 {
		w.effectiveRank = 0
	}
}

// All admission and abort transitions happen under mu. A granted slot is
// already interruptible before its goroutine gets a chance to run.
func (g *PriorityModelGateway) preemptBackground(rank int) {
	if len(g.active) < g.cfg.Concurrency || g.cfg.PreemptMode == "none" {
		return
	}
	for _, w := range g.active {
		if w.abort != nil && g.boosts[w.batchID] == 0 && (!w.aged || rank == 0) {
			select {
			case <-w.abort:
				continue
			default:
				close(w.abort)
				g.stats.PreemptionsTriggered++
				return
			}
		}
	}
}

func (g *PriorityModelGateway) wake() {
	now := g.cfg.NowMs()
	for _, w := range g.queue {
		g.setRank(w)
		w.aged = w.lane == "background" && w.effectiveRank > 0 && now-w.enqueuedMs >= g.cfg.MaxBgWaitMs
	}
	heap.Init(&g.queue)
	// A blocked background root cannot prevent use of the reserved slot.
	var blocked []*waiter
	for len(g.active) < g.cfg.Concurrency && len(g.queue) > 0 {
		w := heap.Pop(&g.queue).(*waiter)
		if w.lane == "background" {
			if g.activeBg >= g.maxBackgroundSlots && g.boosts[w.batchID] == 0 {
				blocked = append(blocked, w)
				continue
			}
			g.activeBg++
			if w.preemptible && g.cfg.PreemptMode != "none" {
				w.abort = make(chan struct{})
			}
		}
		g.active = append(g.active, w)
		close(w.ready)
	}
	for _, w := range blocked {
		heap.Push(&g.queue, w)
	}
}

func (g *PriorityModelGateway) acquire(ctx context.Context, req GenerationRequest, since, slack int64) (*waiter, error) {
	rank := req.PriorityRank
	if rank < 0 {
		rank = 1
		if req.Lane == "foreground" {
			rank = 0
		}
	}
	if !req.RespectPriority {
		rank, slack = 1, 0
	}
	g.mu.Lock()
	g.sequence++
	w := &waiter{lane: req.Lane, batchID: req.BatchID, baseRank: rank, enqueuedMs: since, slackMs: slack,
		preemptible: req.Preemptible && req.RespectPriority && g.caps.SupportsStreamAbort,
		seq:         g.sequence, ready: make(chan struct{})}
	g.setRank(w)
	if req.RespectPriority && (w.lane == "foreground" || g.boosts[w.batchID] > 0) {
		g.preemptBackground(w.effectiveRank)
	}
	heap.Push(&g.queue, w)
	g.wake()
	g.mu.Unlock()
	select {
	case <-w.ready:
		return w, nil
	case <-ctx.Done():
		g.mu.Lock()
		if idx := slices.Index(g.queue, w); idx >= 0 {
			heap.Remove(&g.queue, idx)
		} else {
			g.releaseLocked(w)
		}
		g.mu.Unlock()
		return nil, ctx.Err()
	}
}

func (g *PriorityModelGateway) releaseLocked(w *waiter) {
	i := slices.Index(g.active, w)
	g.active = slices.Delete(g.active, i, i+1)
	if w.lane == "background" {
		g.activeBg--
	}
	g.wake()
}
