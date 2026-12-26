// Package server provides the daemon's run-scoped HTTP API on any net.Listener.
package server

import (
	"bytes"
	"cmp"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"strings"
	"sync"
	"time"

	"github.com/xiaoxiaoniu1/modelscope51-personal-agent/go-daemon/internal/gateway"
	"github.com/xiaoxiaoniu1/modelscope51-personal-agent/go-daemon/internal/policy"
	"github.com/xiaoxiaoniu1/modelscope51-personal-agent/go-daemon/internal/store"
	"github.com/xiaoxiaoniu1/modelscope51-personal-agent/go-daemon/internal/types"
)

type Config struct {
	Concurrency int
	ModelID     string
	BackendKind string
}

type Server struct {
	mux     *http.ServeMux
	store   *store.Store
	backend gateway.Backend
	cfg     Config
	mu      sync.RWMutex
	runs    map[string]*gateway.PriorityModelGateway
	pending sync.Map
}

func NewServer(db *store.Store, backend gateway.Backend, cfg Config) *Server {
	cfg.Concurrency = cmp.Or(cfg.Concurrency, 1)
	cfg.ModelID = cmp.Or(cfg.ModelID, gateway.ModelName(backend))
	s := &Server{store: db, backend: backend, cfg: cfg, mux: http.NewServeMux(),
		runs: make(map[string]*gateway.PriorityModelGateway)}
	s.mux.HandleFunc("GET /v1/health", func(w http.ResponseWriter, r *http.Request) {
		writeJSON(w, http.StatusOK, map[string]any{"status": "ok", "engine": "go-daemon",
			"concurrency": cfg.Concurrency, "model_id": cfg.ModelID, "backend_kind": cfg.BackendKind})
	})
	s.mux.HandleFunc("POST /v1/runs", func(w http.ResponseWriter, r *http.Request) {
		id, err := s.initRun(r)
		respond(w, map[string]string{"run_id": id}, err)
	})
	s.mux.HandleFunc("GET /v1/runs", func(w http.ResponseWriter, _ *http.Request) {
		rows, err := s.store.ListAllRuns()
		respond(w, map[string]any{"runs": rows}, err)
	})
	s.mux.HandleFunc("GET /v1/runs/{run_id}/metadata", func(w http.ResponseWriter, r *http.Request) {
		meta, err := s.store.GetRunMetadata(r.PathValue("run_id"))
		respond(w, map[string]any{"metadata": meta}, err)
	})
	s.run("POST /v1/runs/{run_id}/metadata", s.saveMetadata)
	s.run("POST /v1/runs/{run_id}/gateway/config", s.configure)
	s.run("GET /v1/runs/{run_id}/gateway/utilization", func(_ http.ResponseWriter, _ *http.Request, g *gateway.PriorityModelGateway) (any, error) {
		return g.Snapshot(), nil
	})
	s.run("POST /v1/runs/{run_id}/gateway/boost", s.boost)
	s.run("POST /v1/runs/{run_id}/gateway/validate", s.validate)
	s.run("POST /v1/runs/{run_id}/generate", s.generate)
	s.run("POST /v1/runs/{run_id}/events/record_if_new", s.event)
	s.run("POST /v1/runs/{run_id}/matters/commit", s.commit)
	s.run("POST /v1/runs/{run_id}/outbox/verify_and_deliver", s.verify)
	s.run("POST /v1/runs/{run_id}/outbox/revoke_stale_pending", s.revoke)
	s.read("GET /v1/runs/{run_id}/outbox/status", s.status)
	s.run("POST /v1/runs/{run_id}/policies", s.savePolicy)
	s.run("POST /v1/runs/{run_id}/decisions", s.decision)
	s.run("POST /v1/runs/{run_id}/aliases", s.alias)
	s.read("GET /v1/runs/{run_id}/aliases", s.resolveAlias)
	s.run("POST /v1/runs/{run_id}/usage", s.usage)
	s.read("GET /v1/runs/{run_id}/matters", s.matters)
	s.read("GET /v1/runs/{run_id}/ledger", s.ledger)
	return s
}

func (s *Server) ServeHTTP(w http.ResponseWriter, r *http.Request) { s.mux.ServeHTTP(w, r) }

type runHandler func(http.ResponseWriter, *http.Request, *gateway.PriorityModelGateway) (any, error)

func (s *Server) run(pattern string, fn runHandler) {
	s.registerRun(pattern, fn, false)
}

// Historical reads must not resume a scheduler or rewrite its run metadata.
func (s *Server) read(pattern string, fn runHandler) {
	s.registerRun(pattern, fn, true)
}

func (s *Server) registerRun(pattern string, fn runHandler, allowHistorical bool) {
	s.mux.HandleFunc(pattern, func(w http.ResponseWriter, r *http.Request) {
		s.mu.RLock()
		g := s.runs[r.PathValue("run_id")]
		s.mu.RUnlock()
		known := g != nil
		if !known && allowHistorical {
			meta, err := s.store.GetRunMetadata(r.PathValue("run_id"))
			if err != nil {
				respond(w, nil, err)
				return
			}
			known = meta != nil
		}
		if !known {
			writeJSON(w, http.StatusNotFound, map[string]string{"error": "unknown run_id"})
			return
		}
		value, err := fn(w, r, g)
		respond(w, value, err)
	})
}

type badRequest string

func (e badRequest) Error() string { return string(e) }

func respond(w http.ResponseWriter, value any, err error) {
	if err != nil {
		status := http.StatusInternalServerError
		var bad badRequest
		if errors.As(err, &bad) || errors.Is(err, gateway.ErrInvalidRequest) {
			status = http.StatusBadRequest
		}
		writeJSON(w, status, map[string]string{"error": err.Error()})
	} else if value != nil { // A nil result means the handler already streamed its response.
		writeJSON(w, http.StatusOK, value)
	}
}

func writeJSON(w http.ResponseWriter, code int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	_ = json.NewEncoder(w).Encode(v)
}

// A direct record and a named JSON envelope carry the same Python dataclass.
func readJSON(r *http.Request, dest any, wrappers ...string) error {
	data, err := io.ReadAll(http.MaxBytesReader(nil, r.Body, 8<<20))
	if err != nil {
		return badRequest(err.Error())
	}
	if len(wrappers) > 0 {
		var obj map[string]json.RawMessage
		if err := json.Unmarshal(data, &obj); err != nil {
			return badRequest(err.Error())
		}
		for _, key := range wrappers {
			if wrapped := obj[key]; len(wrapped) != 0 && wrapped[0] == '{' {
				if err := json.Unmarshal(wrapped, dest); err != nil {
					return badRequest(err.Error())
				}
				// Scheduling options next to a nested generation request override its defaults.
				if _, generation := dest.(*gateway.GenerationRequest); !generation {
					return nil
				}
				break
			}
		}
	}
	if bytes.Equal(bytes.TrimSpace(data), []byte("null")) {
		return badRequest("JSON object required")
	}
	if err := json.Unmarshal(data, dest); err != nil {
		return badRequest(err.Error())
	}
	return nil
}

type runRequest struct {
	RunID                    string              `json:"run_id"`
	SessionMode              string              `json:"session_mode"`
	PolicyMode               string              `json:"policy_mode"`
	Concurrency              *int                `json:"concurrency"`
	Speedup                  float64             `json:"speedup"`
	ReserveForegroundSlot    bool                `json:"reserve_foreground_slot"`
	PreemptMode              string              `json:"preempt_mode"`
	EnableSlotEntryFreshness *bool               `json:"enable_slot_entry_freshness"`
	MaxBgWaitMs              int64               `json:"max_bg_wait_ms"`
	MaxPreemptAttempts       int                 `json:"max_preempt_attempts"`
	Metadata                 *types.RunMetadata  `json:"metadata"`
	InitialMatters           []types.MatterState `json:"initial_matters"`
	InitialPolicy            *types.PolicyRule   `json:"initial_policy"`
}

func (s *Server) initRun(r *http.Request) (string, error) {
	in := runRequest{ReserveForegroundSlot: true, PreemptMode: "version_aware_resume"}
	if err := readJSON(r, &in); err != nil {
		return "", err
	}
	switch in.SessionMode {
	case "", "fresh":
		in.RunID = "" // Let the store allocate a new ID, even on a replay.
	case "persistent":
		in.RunID = cmp.Or(in.RunID, "persistent-default")
	case "resume":
		if in.RunID == "" {
			return "", badRequest("resume requires a run_id")
		}
	default:
		return "", badRequest("unknown session_mode")
	}
	if strings.Contains(in.RunID, "/") || in.RunID == "." || in.RunID == ".." {
		return "", badRequest("invalid run_id")
	}
	for _, m := range in.InitialMatters {
		if m.MatterKey == "" || m.Rev < 1 {
			return "", badRequest("invalid initial matter")
		}
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.runs[in.RunID] != nil {
		// Reconnecting must not reset a live scheduler or its accounting.
		return in.RunID, nil
	}
	meta := in.Metadata
	if meta == nil && in.RunID != "" {
		var err error
		meta, err = s.store.GetRunMetadata(in.RunID)
		if err != nil {
			return "", err
		}
	}
	if meta == nil {
		meta = &types.RunMetadata{}
	}
	meta.Concurrency = cmp.Or(meta.Concurrency, s.cfg.Concurrency)
	if in.Concurrency != nil {
		meta.Concurrency = *in.Concurrency
	}
	meta.ModelID = cmp.Or(s.cfg.ModelID, meta.ModelID)
	meta.BackendKind = cmp.Or(s.cfg.BackendKind, meta.BackendKind)
	meta.PolicyMode = cmp.Or(in.PolicyMode, meta.PolicyMode)
	cfg := gateway.Config{Concurrency: meta.Concurrency, PolicyMode: meta.PolicyMode,
		ReserveForegroundSlot: in.ReserveForegroundSlot, PreemptMode: in.PreemptMode,
		EnableSlotEntryFreshness: meta.PolicyMode == "" || meta.PolicyMode == "matter", MaxBgWaitMs: in.MaxBgWaitMs,
		MaxPreemptAttempts: in.MaxPreemptAttempts}
	if in.EnableSlotEntryFreshness != nil {
		cfg.EnableSlotEntryFreshness = *in.EnableSlotEntryFreshness
	}
	if err := cfg.Validate(); err != nil {
		return "", badRequest(err.Error())
	}
	id, err := s.store.InitRun(in.RunID, in.SessionMode)
	if err != nil {
		return "", err
	}
	meta.RunID, cfg.RunID = id, id
	if err := s.store.SaveRunMetadata(*meta); err != nil {
		return "", err
	}
	rules, err := s.store.ListPolicies(id)
	if err != nil {
		return "", err
	}
	if len(rules) > 0 {
		cfg.Policy = policy.NewEngine(&rules[0])
		for _, rule := range rules[1:] {
			cfg.Policy.PushRule(rule)
		}
	} else {
		initial := in.InitialPolicy
		if initial == nil {
			base := policy.NewEngine().ActiveRule(0)
			if len(in.InitialMatters) > 0 {
				base.Owner = in.InitialMatters[0].Owner
			}
			initial = &base
		}
		initial.PolicyRev = cmp.Or(initial.PolicyRev, 1)
		*initial = initial.WithDefaults()
		cfg.Policy = policy.NewEngine(initial)
		if initial.ExpiresAtMs != nil {
			// Persist the fallback revision too so outbox verification still
			// recognizes the active policy after the temporary rule expires.
			base := policy.NewEngine().ActiveRule(0)
			base.PolicyRev, base.Owner = initial.PolicyRev-1, initial.Owner
			if err := s.store.SavePolicy(id, base); err != nil {
				return "", err
			}
		}
		if err := s.store.SavePolicy(id, *initial); err != nil {
			return "", err
		}
		for _, m := range in.InitialMatters {
			m.Owner = cmp.Or(m.Owner, initial.Owner)
			m.Scope = cmp.Or(m.Scope, "group-chat")
			if err := s.store.SaveMatterRevision(id, m); err != nil {
				return "", err
			}
		}
	}
	backend := s.backend
	if in.Speedup > 0 {
		// Replay starts with a utilization probe after Python has seeded the
		// run. Exclude setup time from TTLs, deadlines and chat timestamps.
		start := sync.OnceValue(time.Now)
		speed := in.Speedup
		cfg.NowMs = func() int64 { return int64(time.Since(start()).Seconds() * 1000 * speed) }
		if mock, ok := backend.(*gateway.MockBackend); ok {
			local := *mock
			local.Speedup = speed
			backend = &local
		}
	}
	g, err := gateway.NewPriorityModelGateway(backend, s.store, cfg)
	if err != nil {
		return "", err
	}
	s.runs[id] = g
	return id, nil
}

func (s *Server) configure(_ http.ResponseWriter, r *http.Request, g *gateway.PriorityModelGateway) (any, error) {
	var in struct {
		Mode      string `json:"preempt_mode"`
		Freshness *bool  `json:"enable_slot_entry_freshness"`
		Slots     *int   `json:"max_background_slots"`
		MaxWait   *int64 `json:"max_bg_wait_ms"`
	}
	if err := readJSON(r, &in); err != nil {
		return nil, err
	}
	if err := g.Configure(in.Mode, in.Freshness, in.Slots, in.MaxWait); err != nil {
		return nil, badRequest(err.Error())
	}
	return map[string]any{"ok": true, "capabilities": g.Capabilities()}, nil
}

func (s *Server) boost(_ http.ResponseWriter, r *http.Request, g *gateway.PriorityModelGateway) (any, error) {
	var in struct {
		Action   string   `json:"action"`
		BatchIDs []string `json:"batch_ids"`
		LeaseID  string   `json:"lease_id"`
	}
	if err := readJSON(r, &in); err != nil {
		return nil, err
	}
	switch in.Action {
	case "acquire":
		if len(in.BatchIDs) == 0 {
			return nil, badRequest("batch_ids required")
		}
		return map[string]string{"lease_id": g.AcquireBoost(in.BatchIDs)}, nil
	case "release":
		if in.LeaseID == "" {
			return nil, badRequest("lease_id required")
		}
		g.ReleaseBoost(in.LeaseID)
		return map[string]bool{"ok": true}, nil
	default:
		return nil, badRequest("unknown boost action")
	}
}

func (s *Server) generate(w http.ResponseWriter, r *http.Request, g *gateway.PriorityModelGateway) (any, error) {
	req := gateway.DefaultRequest()
	if err := readJSON(r, &req, "request", "req"); err != nil {
		return nil, err
	}
	return s.execute(w, r, g, req)
}
