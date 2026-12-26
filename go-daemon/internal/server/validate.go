package server

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"net/http"
	"time"

	"github.com/xiaoxiaoniu1/modelscope51-personal-agent/go-daemon/internal/gateway"
	"github.com/xiaoxiaoniu1/modelscope51-personal-agent/go-daemon/internal/types"
)

type validationKey struct{ run, id string }

// interactive_validation opts into NDJSON. Each "validate" line is answered
// with POST gateway/validate {"validation_id": "...", "decision": {...}}.
// Python can run its closure against its own mutable batch at actual admission,
// including after every preemption. The original stream ends in result or error.
func (s *Server) execute(w http.ResponseWriter, r *http.Request, g *gateway.PriorityModelGateway, req gateway.GenerationRequest) (any, error) {
	if !req.InteractiveValidation {
		return g.Execute(r.Context(), req)
	}
	if req.ValidateAgainstStore {
		return nil, badRequest("choose one validation method")
	}
	ctx, cancel := context.WithCancel(r.Context())
	defer cancel()
	w.Header().Set("Content-Type", "application/x-ndjson")
	enc := json.NewEncoder(w)
	var validationErr error
	req.Validator = func(current gateway.GenerationRequest, partial string, now int64) types.RecoveryDecision {
		var token [16]byte
		if _, err := rand.Read(token[:]); err != nil {
			validationErr = err
			cancel()
			return types.RecoveryDecision{}
		}
		key := validationKey{r.PathValue("run_id"), hex.EncodeToString(token[:])}
		replies := make(chan types.RecoveryDecision, 1)
		s.pending.Store(key, replies)
		defer s.pending.Delete(key)
		validationErr = enc.Encode(map[string]any{"type": "validate", "validation_id": key.id,
			"request": current, "partial": partial, "now_ms": now})
		if validationErr == nil {
			validationErr = http.NewResponseController(w).Flush()
		}
		if validationErr == nil {
			select {
			case d := <-replies:
				return d
			case <-ctx.Done():
				validationErr = ctx.Err()
			case <-time.After(30 * time.Second):
				validationErr = errors.New("validation timed out")
			}
		}
		cancel()
		return types.RecoveryDecision{}
	}
	res, err := g.Execute(ctx, req)
	if validationErr != nil {
		err = validationErr
	}
	if err != nil {
		_ = enc.Encode(map[string]any{"type": "error", "error": err.Error()})
	} else {
		_ = enc.Encode(map[string]any{"type": "result", "result": res})
	}
	return nil, nil
}

func (s *Server) validate(_ http.ResponseWriter, r *http.Request, _ *gateway.PriorityModelGateway) (any, error) {
	var reply struct {
		ID       string                 `json:"validation_id"`
		Decision types.RecoveryDecision `json:"decision"`
	}
	if err := readJSON(r, &reply); err != nil {
		return nil, err
	}
	switch reply.Decision.Action {
	case types.RecoveryResume, types.RecoveryRestart, types.RecoveryDiscard, types.RecoveryReroute, types.RecoveryCorrect:
	default:
		return nil, badRequest("invalid recovery action")
	}
	key := validationKey{r.PathValue("run_id"), reply.ID}
	ch, ok := s.pending.LoadAndDelete(key)
	if !ok {
		return nil, badRequest("unknown or expired validation_id")
	}
	ch.(chan types.RecoveryDecision) <- reply.Decision
	return map[string]bool{"ok": true}, nil
}
