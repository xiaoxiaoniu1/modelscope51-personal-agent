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

func (s *Server) saveMetadata(_ http.ResponseWriter, r *http.Request, _ *gateway.PriorityModelGateway) (any, error) {
	var meta types.RunMetadata
	if err := readJSON(r, &meta, "metadata"); err != nil {
		return nil, err
	}
	if meta.RunID != r.PathValue("run_id") {
		return nil, badRequest("metadata run_id does not match the current run")
	}
	return map[string]bool{"ok": true}, s.store.SaveRunMetadata(meta)
}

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

func (s *Server) revoke(_ http.ResponseWriter, r *http.Request, _ *gateway.PriorityModelGateway) (any, error) {
	var in struct {
		MatterKey string `json:"matter_key"`
		LatestRev int    `json:"latest_rev"`
	}
	if err := readJSON(r, &in); err != nil {
		return nil, err
	}
	if in.MatterKey == "" || in.LatestRev < 1 {
		return nil, badRequest("matter_key and positive latest_rev required")
	}
	n, err := s.store.RevokeStalePending(r.PathValue("run_id"), in.MatterKey, in.LatestRev)
	return map[string]int{"revoked": n}, err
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
	// A temporary initial policy at revision one has a fallback at zero.
	// Distinguish that explicit value from a missing revision.
	type wire types.PolicyRule
	rule := wire{PolicyRev: -1}
	if err := readJSON(r, &rule, "rule", "policy"); err != nil {
		return nil, err
	}
	if rule.PolicyRev < 0 {
		return nil, badRequest("nonnegative policy_rev required")
	}
	return map[string]bool{"ok": true}, g.SavePolicy(types.PolicyRule(rule).WithDefaults())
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

func (s *Server) resolveAlias(_ http.ResponseWriter, r *http.Request, _ *gateway.PriorityModelGateway) (any, error) {
	alias := r.URL.Query().Get("opaque_id")
	if alias == "" {
		return nil, badRequest("opaque_id required")
	}
	raw, ok, err := s.store.ResolveOpaqueMapping(r.PathValue("run_id"), alias)
	if !ok {
		return map[string]any{"raw_value": nil}, err
	}
	return map[string]string{"raw_value": raw}, err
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
	id := r.PathValue("run_id")
	owner, scope := cmp.Or(q.Get("owner"), "demo-user"), cmp.Or(q.Get("scope"), "group-chat")
	ms, err := s.store.QueryMattersAsOf(id, owner, scope, asOf)
	if err != nil {
		return nil, err
	}
	rules, err := s.store.ListPolicies(id)
	if err != nil {
		return nil, err
	}
	var active *types.PolicyRule
	for i := len(rules) - 1; i >= 0; i-- {
		p := &rules[i]
		if p.Owner == owner && (p.Scope == "*" || p.Scope == scope) && p.CreatedAtMs <= asOf && p.IsActiveAt(asOf) {
			active = p
			break
		}
	}
	return map[string]any{"matters": ms, "policy": active}, nil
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
	var stats *types.GatewayPreemptionStats
	if g != nil {
		snap := g.Snapshot()
		stats = &snap.Stats
	}
	decisions, err := s.store.ListDecisions(id)
	return map[string]any{"outbox": out, "usage_ledger": ledger, "event_decisions": decisions,
		"gateway_stats": stats, "runs": []*types.RunMetadata{meta}}, err
}
