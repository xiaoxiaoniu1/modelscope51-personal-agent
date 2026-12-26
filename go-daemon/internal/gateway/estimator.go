package gateway

import (
	"math"
	"sync"

	"github.com/xiaoxiaoniu1/modelscope51-personal-agent/go-daemon/internal/types"
)

func EstimateTokens(text string) int {
	if text == "" {
		return 1
	}
	cjk, other := 0, 0
	for _, r := range text {
		if r >= '\u4e00' && r <= '\u9fff' {
			cjk++
		} else {
			other++
		}
	}
	return max(4, cjk+int(math.Ceil(float64(other)/3.6)))
}

type busySample struct{ end, duration int64 }

type OnlineLatencyEstimator struct {
	mu                                                 sync.Mutex
	BaseMs, PrefillMsPerTok, DecodeMsPerTok, EwmaAlpha float64
	busy                                               [24]busySample
	next                                               int
}

func NewOnlineLatencyEstimator() *OnlineLatencyEstimator {
	return &OnlineLatencyEstimator{BaseMs: 35, PrefillMsPerTok: 0.45, DecodeMsPerTok: 14, EwmaAlpha: 0.25}
}

func (e *OnlineLatencyEstimator) PredictMs(promptTokens, expectedOutputTokens int) int64 {
	e.mu.Lock()
	defer e.mu.Unlock()
	return max(15, int64(e.BaseMs+e.PrefillMsPerTok*float64(max(1, promptTokens))+
		e.DecodeMsPerTok*float64(max(1, expectedOutputTokens))))
}

func (e *OnlineLatencyEstimator) Observe(u types.UsageRecord, execStartedMs int64) {
	e.mu.Lock()
	defer e.mu.Unlock()
	pre := float64(max(1, u.FirstTokenMs-execStartedMs)) / float64(max(16, u.UncachedPromptTokens()))
	dec := float64(max(1, u.DoneMs-u.FirstTokenMs)) / float64(max(1, u.CompletionTokens))
	a := e.EwmaAlpha
	e.PrefillMsPerTok = (1-a)*e.PrefillMsPerTok + a*min(5, pre)
	e.DecodeMsPerTok = (1-a)*e.DecodeMsPerTok + a*min(80, dec)
	e.busy[e.next] = busySample{u.DoneMs, max(1, u.DoneMs-execStartedMs)}
	e.next = (e.next + 1) % len(e.busy)
}

func (e *OnlineLatencyEstimator) RollingUtilization(nowMs int64, concurrency, queuedBg int, windowMs int64) float64 {
	e.mu.Lock()
	defer e.mu.Unlock()
	var busy int64
	for _, s := range e.busy {
		if s.end >= nowMs-windowMs {
			busy += s.duration
		}
	}
	rho := float64(busy)/max(1, float64(windowMs)*float64(concurrency)) + float64(queuedBg)*0.22/float64(max(1, concurrency))
	return math.RoundToEven(min(2, rho)*1000) / 1000
}
