package gateway

import (
	"cmp"
	"fmt"
	"path"
	"regexp"
	"slices"
	"strings"

	"github.com/xiaoxiaoniu1/modelscope51-personal-agent/go-daemon/internal/types"
)

type ownerClaim struct {
	rev       int
	requestID string
}

func (g *PriorityModelGateway) SavePolicy(rule types.PolicyRule) error {
	g.stateMu.Lock()
	defer g.stateMu.Unlock()
	if err := g.store.SavePolicy(g.cfg.RunID, rule); err != nil {
		return err
	}
	g.cfg.Policy.PushRule(rule)
	return nil
}

func (g *PriorityModelGateway) promptAliases(req *GenerationRequest) (map[string]string, error) {
	var events, refs []string
	add := func(d types.MatterDelta) {
		events = append(events, d.EventID)
		events = append(events, d.SourceEventIDs...)
		refs = append(refs, d.EvidenceRef)
		refs = append(refs, d.EvidenceRefs...)
	}
	if req.Delta != nil {
		add(*req.Delta)
	}
	for _, d := range req.DigestItems {
		add(d)
	}
	aliases, err := g.store.PromptAliases(g.cfg.RunID, events, refs)
	if err != nil {
		return nil, err
	}
	for raw, alias := range aliases {
		base := path.Base(raw)
		if base != raw && strings.HasPrefix(alias, "ref#") && strings.Contains(base, ".") &&
			(aliases[base] == "" || alias < aliases[base]) {
			aliases[base] = alias
		}
	}
	return aliases, nil
}

func alnum(b byte) bool {
	return b >= 'a' && b <= 'z' || b >= 'A' && b <= 'Z' || b >= '0' && b <= '9'
}

// Replace longer identifiers first; do not replace a short ID inside a word.
func redact(text string, aliases map[string]string) string {
	var keys []string
	for raw := range aliases {
		if raw != "" && strings.Contains(text, raw) {
			keys = append(keys, raw)
		}
	}
	if len(keys) == 0 {
		return text
	}
	slices.SortFunc(keys, func(a, b string) int { return len(b) - len(a) })
	var out strings.Builder
	for i := 0; i < len(text); {
		// Preserve existing opaque aliases even for numeric event IDs.
		if strings.HasPrefix(text[i:], "ev#") || strings.HasPrefix(text[i:], "ref#") {
			j := i + strings.IndexByte(text[i:], '#') + 1
			for j < len(text) && text[j] >= '0' && text[j] <= '9' {
				j++
			}
			out.WriteString(text[i:j])
			i = j
			continue
		}
		matched := false
		if i == 0 || !alnum(text[i-1]) {
			for _, raw := range keys {
				j := i + len(raw)
				if strings.HasPrefix(text[i:], raw) && (j == len(text) || !alnum(text[j])) {
					out.WriteString(aliases[raw])
					i = j
					matched = true
					break
				}
			}
		}
		if !matched {
			out.WriteByte(text[i])
			i++
		}
	}
	return out.String()
}

func decision(action types.RecoveryAction, reason string) types.RecoveryDecision {
	return types.RecoveryDecision{Action: action, Reason: reason}
}

func (g *PriorityModelGateway) validateStore(req *GenerationRequest, now int64) (types.RecoveryDecision, error) {
	g.stateMu.Lock()
	defer g.stateMu.Unlock()
	key, id := req.BoundMatterKey, g.cfg.RunID
	if key == "digest:batch" {
		return g.validateDigest(req, now)
	}
	state, err := g.store.LatestMatter(id, key)
	if err != nil || state == nil {
		return decision(types.RecoveryDiscard, "missing matter"), err
	}
	claim := g.dispatchedOwner[key]
	cancelNotice := req.Delta != nil && req.Delta.ChangeKind == types.ChangeCancelled
	if state.Status == "cancelled" && !cancelNotice ||
		claim.rev >= state.Rev && claim.requestID != "" && claim.requestID != req.RequestID {
		return decision(types.RecoveryDiscard, "cancelled or superseded"), nil
	}
	if sent, err := g.store.HasDeliveredNotify(id, key, state.Rev); err != nil || sent {
		return decision(types.RecoveryDiscard, "already delivered"), err
	}
	newer := req.BoundMatterRev != nil && state.Rev > *req.BoundMatterRev
	latest := types.MatterDelta{}
	if req.Delta != nil {
		latest = *req.Delta
	}
	if latest.MatterKey != "" && latest.MatterKey != key {
		return types.RecoveryDecision{}, fmt.Errorf("%w: delta bound to another matter", ErrInvalidRequest)
	}
	latest.MatterKey, latest.Scope = key, state.Scope
	if latest.Rev != state.Rev {
		latest.Rev, latest.NewSummary = state.Rev, state.Summary
		latest.EventTimeMs, latest.ReadyTimeMs = state.LastEventTimeMs, state.UpdatedAtMs
		// MatterState may not carry source event IDs for the new revision.
		// Never attribute the new content to an older observation.
		if newer {
			latest.EventID, latest.SourceEventIDs, latest.EvidenceRef = "", nil, ""
		}
		latest.EvidenceRefs = state.EvidenceRefs
		if len(state.EvidenceRefs) > 0 {
			latest.EvidenceRef = state.EvidenceRefs[len(state.EvidenceRefs)-1]
		}
		latest.ChangedFields = nil
	}
	latest.NewSummary = cmp.Or(latest.NewSummary, state.Summary)
	latest.ChangeKind = cmp.Or(latest.ChangeKind, types.ChangeUpdated)
	if latest.KindTag == "" {
		kind, _, _ := strings.Cut(key, ":")
		latest.KindTag = kind + "." + string(latest.ChangeKind)
	}
	req.Delta = &latest
	route, rule := g.cfg.Policy.DecideRoute(latest, now)
	if state.Owner != "" && state.Owner != rule.Owner {
		return decision(types.RecoveryDiscard, "different owner"), nil
	}
	if route == types.RouteDigest {
		return decision(types.RecoveryReroute, "digest policy"), nil
	}
	if route != types.RouteNotify {
		return decision(types.RecoveryDiscard, "notification disabled"), nil
	}
	g.dispatchedOwner[key] = ownerClaim{state.Rev, req.RequestID}
	if !newer {
		return decision(types.RecoveryResume, "unchanged"), nil
	}
	correct, err := g.store.HasDeliveredEarlierRev(id, key, state.Rev)
	if err != nil {
		return types.RecoveryDecision{}, err
	}
	d := decision(types.RecoveryRestart, "newer revision")
	if correct {
		d.Action = types.RecoveryCorrect
	}
	d.LatestMatterRev, d.LatestPolicyRev = &state.Rev, &rule.PolicyRev
	aliases, err := g.promptAliases(req)
	if err != nil {
		return types.RecoveryDecision{}, err
	}
	d.UpdatedUserPrompt = notifyPrompt(*state, latest, rule, correct, aliases[latest.EvidenceRef])
	return d, nil
}

var (
	alert    = regexp.MustCompile(`(?i)告警|故障|报错|异常|崩溃|渗水|漏水|\boom\b|error|failed`)
	travel   = regexp.MustCompile(`(?i)列车|高铁|动车|车次|航班|班车|接驳车|登机|检票|站台|乘车|flight|train|shuttle`)
	activity = regexp.MustCompile(`(?i)维修|定制|寄养|取件|取货|门诊|挂号|就诊|诊室|预约|实训|集训|工作坊|沙龙|讲座|论坛|读书会|答疑|答辩|排练|体验|repair|pickup|pet boarding|appointment|workshop`)
	meeting  = regexp.MustCompile(`(?i)组会|例会|评审会|研讨会|会议|面试|一面|二面|碰头|meeting|interview`)
)

func matterCategory(key, text string) string {
	switch {
	case strings.HasPrefix(key, "incident:") || alert.MatchString(text):
		return "告警"
	case travel.MatchString(text):
		return "出行"
	case activity.MatchString(text):
		return "预约/活动"
	case meeting.MatchString(strings.ReplaceAll(text, "会议室", "")):
		return "会议/面试"
	case strings.HasPrefix(key, "thread:"):
		return "会话动态"
	}
	return "待办事项"
}

func notifyPrompt(m types.MatterState, d types.MatterDelta, rule types.PolicyRule, correct bool, ref string) string {
	summary := strings.TrimSpace(d.NewSummary)
	if m.Title != "" && !strings.Contains(summary, m.Title) {
		summary = strings.TrimSuffix(m.Title+" · "+summary, " · ")
	}
	if m.Status == "cancelled" {
		if details := strings.TrimSpace(m.ScheduledTime + " " + m.Location); details != "" {
			summary += "（已取消的安排 " + details + "）"
		}
	} else {
		if !strings.Contains(summary, m.ScheduledTime) {
			summary += " · 时间 " + m.ScheduledTime
		}
		if !strings.Contains(summary, m.Location) {
			summary += " · 地点 " + m.Location
		}
	}
	correction := ""
	if correct {
		correction = "[更正] "
	}
	return fmt.Sprintf("规则v%d: %s\n%s事项名称: %s（类别: %s, 内部标识: %s, rev=%d, 变更: %s）\n新状态: %s | 证据: %s",
		rule.PolicyRev, rule.RawInstruction, correction, m.Title, matterCategory(m.MatterKey, m.Title+" "+summary), m.MatterKey, m.Rev, d.ChangeKind, summary, ref)
}

func (g *PriorityModelGateway) validateDigest(req *GenerationRequest, now int64) (types.RecoveryDecision, error) {
	rule := g.cfg.Policy.ActiveRule(now)
	var valid []types.MatterDelta
	type identity struct {
		event, key string
		rev        int
	}
	seen := make(map[identity]bool)
	for _, d := range req.DigestItems {
		k := identity{d.EventID, d.MatterKey, d.Rev}
		if seen[k] {
			continue
		}
		seen[k] = true
		sent, err := g.store.HasDeliveredNotify(g.cfg.RunID, d.MatterKey, d.Rev)
		if err != nil {
			return types.RecoveryDecision{}, err
		}
		if sent {
			continue
		}
		// Posts in a shared thread are independent observations.
		if !strings.HasPrefix(d.MatterKey, "thread:") {
			m, err := g.store.LatestMatter(g.cfg.RunID, d.MatterKey)
			if err != nil {
				return types.RecoveryDecision{}, err
			}
			if m == nil || m.Rev != d.Rev || m.Status == "cancelled" || d.ChangeKind == types.ChangeCancelled || (m.Owner != "" && m.Owner != rule.Owner) {
				continue
			}
			d.NewSummary = cmp.Or(d.NewSummary, m.Summary)
			d.Scope = cmp.Or(d.Scope, m.Scope)
			if d.EvidenceRef == "" && len(m.EvidenceRefs) > 0 {
				d.EvidenceRef = m.EvidenceRefs[len(m.EvidenceRefs)-1]
			}
		}
		route, _ := g.cfg.Policy.DecideRoute(d, now)
		if route != types.RouteIgnore && route != types.RouteSilentRecord {
			valid = append(valid, d)
		}
	}
	changed := len(valid) != len(req.DigestItems)
	req.DigestItems = valid
	if len(valid) == 0 {
		return decision(types.RecoveryDiscard, "empty digest"), nil
	}
	if !changed && req.BoundPolicyRev != nil && *req.BoundPolicyRev == rule.PolicyRev {
		return decision(types.RecoveryResume, "digest still valid"), nil
	}
	slices.SortStableFunc(valid, func(a, b types.MatterDelta) int {
		if isStructured(a) != isStructured(b) {
			if isStructured(a) {
				return -1
			}
			return 1
		}
		return cmp.Or(cmp.Compare(a.EventTimeMs, b.EventTimeMs), cmp.Compare(a.ReadyTimeMs, b.ReadyTimeMs))
	})
	aliases, err := g.promptAliases(req)
	if err != nil {
		return types.RecoveryDecision{}, err
	}
	var prompt strings.Builder
	fmt.Fprintf(&prompt, "用户规则v%d: %s", rule.PolicyRev, rule.RawInstruction)
	const limit = 10
	maxRev := 0
	for _, item := range valid {
		maxRev = max(maxRev, item.Rev)
	}
	for _, d := range valid[:min(limit, len(valid))] {
		fmt.Fprintf(&prompt, "\n- %s (ref=%s)", d.NewSummary, aliases[d.EvidenceRef])
	}
	if len(valid) > limit {
		fmt.Fprintf(&prompt, "\n(另有同频道常规动态 %d 条因篇幅折叠)", len(valid)-limit)
	}
	d := decision(types.RecoveryRestart, "digest membership or policy changed")
	d.UpdatedUserPrompt, d.LatestMatterRev, d.LatestPolicyRev = prompt.String(), &maxRev, &rule.PolicyRev
	return d, nil
}

func isStructured(d types.MatterDelta) bool { return !strings.HasPrefix(d.MatterKey, "thread:") }
