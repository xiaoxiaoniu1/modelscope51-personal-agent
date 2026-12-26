package server

import (
	"cmp"
	"encoding/json"
	"math"
	"net/http"
	"strconv"

	"github.com/xiaoxiaoniu1/modelscope51-personal-agent/go-daemon/internal/gateway"
	"github.com/xiaoxiaoniu1/modelscope51-personal-agent/go-daemon/internal/store"
	"github.com/xiaoxiaoniu1/modelscope51-personal-agent/go-daemon/internal/types"
)

func (s *Server) event(_ http.ResponseWriter, r *http.Request, _ *gateway.PriorityModelGateway) (any, error) {
	var event types.SignalEnvelope
	if err := readJSON(r, &event, "event", "env"); err != nil {
		return nil, err
	}
	if event.EventID == "" {
		return nil, badRequest("event_id required")
	}
	fresh, err := s.store.RecordEventIfNew(r.PathValue("run_id"), event)
	return map[string]bool{"is_new": fresh}, err
}

type verification struct {
	DeliveryID      string            `json:"delivery_id"`
	LatestMatterRev int               `json:"latest_matter_rev"`
	ActivePolicyRev int               `json:"active_policy_rev"`
	AllowedRoute    types.ActionRoute `json:"allowed_route"`
	NowMs           *int64            `json:"now_ms"`
}

func (s *Server) commit(_ http.ResponseWriter, r *http.Request, _ *gateway.PriorityModelGateway) (any, error) {
	var in struct {
		verification
		State  *types.MatterState `json:"state"`
		Entry  *types.OutboxEntry `json:"entry"`
		Revoke *bool              `json:"revoke_older_pending"`
		Verify json.RawMessage    `json:"verify_and_deliver"`
	}
	if err := readJSON(r, &in); err != nil {
		return nil, err
	}
	m, e := in.State, in.Entry
	if m == nil && e == nil {
		return nil, badRequest("state or entry required")
	}
	if m != nil && (m.MatterKey == "" || m.Rev < 1) {
		return nil, badRequest("invalid matter state")
	}
	if e != nil && (e.DeliveryID == "" || e.MatterKey == "" || e.Route == "") {
		return nil, badRequest("invalid outbox entry")
	}
	id, revoke := r.PathValue("run_id"), in.Revoke == nil || *in.Revoke
	switch string(in.Verify) {
	case "", "false", "null":
		inserted, revoked, err := s.store.CommitMatterAndOutbox(id, m, e, revoke)
		return map[string]any{"inserted": inserted, "revoked": revoked}, err
	case "true":
		// The same verification fields can be sent beside or inside verify_and_deliver.
	default:
		if err := json.Unmarshal(in.Verify, &in.verification); err != nil {
			return nil, badRequest(err.Error())
		}
	}
	if e == nil || in.DeliveryID != "" && e.DeliveryID != in.DeliveryID {
		return nil, badRequest("verification requires a matching entry")
	}
	if in.NowMs == nil {
		in.NowMs = &e.CreatedMs
	}
	inserted, revoked, delivered, reason, err := s.store.CommitAndVerify(id, m, *e, revoke,
		in.LatestMatterRev, cmp.Or(in.ActivePolicyRev, e.PolicyRev), cmp.Or(in.AllowedRoute, e.Route), *in.NowMs)
	return map[string]any{"inserted": inserted, "revoked": revoked, "delivered": delivered, "reason": reason}, err
}

func (s *Server) verify(_ http.ResponseWriter, r *http.Request, _ *gateway.PriorityModelGateway) (any, error) {
	var in verification
	if err := readJSON(r, &in); err != nil {
		return nil, err
	}
	if in.DeliveryID == "" || in.AllowedRoute == "" || in.NowMs == nil {
		return nil, badRequest("delivery_id, allowed_route and now_ms required")
	}
	ok, reason, err := s.store.VerifyAndDeliver(r.PathValue("run_id"), in.DeliveryID, in.LatestMatterRev,
		in.ActivePolicyRev, in.AllowedRoute, *in.NowMs)
	return map[string]any{"ok": ok, "delivered": ok, "reason": reason}, err
}

func (s *Server) status(_ http.ResponseWriter, r *http.Request, _ *gateway.PriorityModelGateway) (any, error) {
	q := r.URL.Query()
	id, key := r.PathValue("run_id"), q.Get("matter_key")
	rev, err := strconv.Atoi(cmp.Or(q.Get("matter_rev"), q.Get("rev"), q.Get("latest_rev"), q.Get("latest_matter_rev")))
	if err != nil || key == "" {
		return nil, badRequest("matter_key and numeric matter_rev required")
	}
	earlier, err := s.store.HasDeliveredEarlierRev(id, key, rev)
	if err != nil {
		return nil, err
	}
	current, err := s.store.HasDeliveredNotify(id, key, rev)
	return map[string]bool{"has_delivered_earlier_rev": earlier, "has_delivered_notify": current}, err
}

func (s *Server) savePolicy(_ http.ResponseWriter, r *http.Request, g *gateway.PriorityModelGateway) (any, error) {
	var rule types.PolicyRule
	if err := readJSON(r, &rule, "rule", "policy"); err != nil {
		return nil, err
	}
	if rule.PolicyRev < 1 {
		return nil, badRequest("positive policy_rev required")
	}
	return map[string]bool{"ok": true}, g.SavePolicy(rule)
}

func (s *Server) decision(_ http.ResponseWriter, r *http.Request, _ *gateway.PriorityModelGateway) (any, error) {
	var d types.DecisionRecord
	if err := readJSON(r, &d, "decision"); err != nil {
		return nil, err
	}
	if d.Stage == "" || d.Decision == "" {
		return nil, badRequest("stage and decision required")
	}
	err := s.store.RecordDecision(r.PathValue("run_id"), d.EventID, d.Stage, d.Decision, store.DecisionOpts{
		Reason: d.Reason, AtMs: d.AtMs, OpaqueEventID: d.OpaqueEventID, Score: d.Score,
		TauDrop: d.TauDrop, TauDefer: d.TauDefer, MatterKey: d.MatterKey, MatterRev: d.MatterRev, PolicyRev: d.PolicyRev})
	return map[string]bool{"ok": true}, err
}

func (s *Server) alias(_ http.ResponseWriter, r *http.Request, _ *gateway.PriorityModelGateway) (any, error) {
	var in struct {
		OpaqueID string `json:"opaque_id"`
		Alias    string `json:"alias"`
		Kind     string `json:"kind"`
		RawValue string `json:"raw_value"`
	}
	if err := readJSON(r, &in); err != nil {
		return nil, err
	}
	alias := cmp.Or(in.OpaqueID, in.Alias)
	if alias == "" || in.Kind == "" {
		return nil, badRequest("opaque_id and kind required")
	}
	id := r.PathValue("run_id")
	if err := s.store.RecordOpaqueMapping(id, alias, in.Kind, in.RawValue); err != nil {
		raw, ok, lookupErr := s.store.ResolveOpaqueMapping(id, alias)
		if lookupErr != nil || !ok {
			return nil, err
		}
		if raw != in.RawValue {
			return nil, badRequest("opaque_id already assigned")
		}
	}
	return map[string]bool{"ok": true}, nil
}

func (s *Server) usage(_ http.ResponseWriter, r *http.Request, _ *gateway.PriorityModelGateway) (any, error) {
	var u types.UsageRecord
	if err := readJSON(r, &u, "usage"); err != nil {
		return nil, err
	}
	if u.RequestID == "" || u.Attempt < 1 || u.PromptTokens < 0 || u.CompletionTokens < 0 || u.CachedTokens < 0 {
		return nil, badRequest("invalid usage record")
	}
	return map[string]bool{"ok": true}, s.store.RecordUsage(r.PathValue("run_id"), u)
}

func (s *Server) matters(_ http.ResponseWriter, r *http.Request, _ *gateway.PriorityModelGateway) (any, error) {
	q := r.URL.Query()
	asOf := int64(math.MaxInt64)
	if q.Has("as_of_ms") {
		var err error
		asOf, err = strconv.ParseInt(q.Get("as_of_ms"), 10, 64)
		if err != nil {
			return nil, badRequest("invalid as_of_ms")
		}
	}
	ms, err := s.store.QueryMattersAsOf(r.PathValue("run_id"), cmp.Or(q.Get("owner"), "demo-user"),
		cmp.Or(q.Get("scope"), "group-chat"), asOf)
	return map[string]any{"matters": ms}, err
}

func (s *Server) ledger(_ http.ResponseWriter, r *http.Request, g *gateway.PriorityModelGateway) (any, error) {
	id := r.PathValue("run_id")
	meta, err := s.store.GetRunMetadata(id)
	if err != nil {
		return nil, err
	}
	out, err := s.store.ListOutbox(id)
	if err != nil {
		return nil, err
	}
	rows, err := s.store.ListUsage(id)
	if err != nil {
		return nil, err
	}
	type usage types.UsageRecord
	type ledgerRow struct {
		usage
		Uncached int `json:"uncached_prompt_tokens"`
		Total    int `json:"total_tokens"`
	}
	ledger := make([]ledgerRow, len(rows))
	for i, row := range rows {
		ledger[i] = ledgerRow{usage(row), row.UncachedPromptTokens(), row.TotalTokens()}
	}
	decisions, err := s.store.ListDecisions(id)
	return map[string]any{"outbox": out, "usage_ledger": ledger, "event_decisions": decisions,
		"gateway_stats": g.Snapshot().Stats, "runs": []*types.RunMetadata{meta}}, err
}
