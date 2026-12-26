// Package policy evaluates versioned notification preferences compiled for a single run.
package policy

import (
	"regexp"
	"slices"
	"strings"
	"sync"
	"unicode"

	"github.com/xiaoxiaoniu1/modelscope51-personal-agent/go-daemon/internal/types"
)

type Engine struct {
	mu    sync.Mutex
	stack []types.PolicyRule
}

// NewEngine accepts an optional initial rule. A temporary initial rule needs
// a base revision to fall back to when it expires.
func NewEngine(initial ...*types.PolicyRule) *Engine {
	base := types.PolicyRule{
		PolicyRev:     1,
		DefaultAction: types.RouteDigest,
		Exceptions: []types.PolicyException{
			{KindPrefix: "meeting.", Action: types.RouteNotify},
			{KindPrefix: "incident.", Action: types.RouteNotify},
			{KindPrefix: "urgent.", Action: types.RouteNotify},
		},
		RawInstruction: "默认策略：重要日程变更与紧急告警即时提醒，普通资讯稍后汇总，附和与重复自动折叠",
	}.WithDefaults()
	if len(initial) == 0 || initial[0] == nil {
		return &Engine{stack: []types.PolicyRule{base}}
	}
	rule := cloneRule(*initial[0]).WithDefaults()
	if rule.ExpiresAtMs == nil {
		return &Engine{stack: []types.PolicyRule{rule}}
	}
	base.PolicyRev, base.Owner = rule.PolicyRev-1, rule.Owner
	return &Engine{stack: []types.PolicyRule{base, rule}}
}

// Neither a caller's input nor a returned snapshot may mutate a stored revision.
func cloneRule(rule types.PolicyRule) types.PolicyRule {
	if rule.ExpiresAtMs != nil {
		expiry := *rule.ExpiresAtMs
		rule.ExpiresAtMs = &expiry
	}
	rule.FocusKeywords = slices.Clone(rule.FocusKeywords)
	rule.ExcludedKeywords = slices.Clone(rule.ExcludedKeywords)
	rule.Exceptions = slices.Clone(rule.Exceptions)
	for i := range rule.Exceptions {
		exc := &rule.Exceptions[i]
		exc.Keywords = slices.Clone(exc.Keywords)
		exc.ExcludeKeywords = slices.Clone(exc.ExcludeKeywords)
		exc.RequiredStatusCues = slices.Clone(exc.RequiredStatusCues)
		exc.ExcludedStatusCues = slices.Clone(exc.ExcludedStatusCues)
	}
	return rule
}

func (e *Engine) PushRule(rule types.PolicyRule) {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.stack = append(e.stack, cloneRule(rule).WithDefaults())
}

func (e *Engine) ActiveRule(nowMs int64) types.PolicyRule {
	e.mu.Lock()
	defer e.mu.Unlock()
	for len(e.stack) > 1 && !e.stack[len(e.stack)-1].IsActiveAt(nowMs) {
		e.stack = e.stack[:len(e.stack)-1]
	}
	return cloneRule(e.stack[len(e.stack)-1])
}

var (
	failure = []string{
		"失败", "报错", "异常", "故障", "退", "崩溃", "超时", "错误", "禁止", "oom", "fail",
		"error", "broken", "denied", "alert", "99%", "100%", "告警", "exited", "killed", "failed", "failure",
	}
	success = []string{
		"全部通过", "均通过", "测试通过", "构建成功", "运行正常", "已恢复正常", "无异常",
		"all passed", "succeeded", "healthy", "成功", "通过", "恢复正常", "success", "passed",
	}
	conditions = map[string]struct{ required, excluded []string }{
		"failure":   {failure, success},
		"success":   {success, failure},
		"cancelled": {[]string{"取消", "不开了", "已作废", "cancel", "cancelled", "canceled"}, []string{"恢复", "重开", "照常"}},
		"changed":   {[]string{"变动", "变化", "变更", "改期", "调整", "改为", "改到", "改至", "created", "updated", "reverted", "reopened"}, nil},
	}
	negation      = regexp.MustCompile(`(?:未|没有|无|没|并非|不是|不|非|(?:^|[^\pL\pN_])(?:not|no))$`)
	topicSynonyms = map[string][]string{
		"面试": {"一面", "二面", "三面", "终面"},
		"会议": {"组会", "例会", "评审会", "研讨会"},
		"列车": {"高铁", "动车", "车次"},
	}
	longCJK = regexp.MustCompile(`^[\x{4e00}-\x{9fff}]{4,}$`)
)

// Consume the longest cue at the earliest match, even when negated. Otherwise
// a suffix such as "通过" inside "未测试通过" would count as a positive cue.
func containsStatus(text string, cues []string) bool {
	for offset := 0; offset < len(text); {
		start, end := len(text), 0
		for _, cue := range cues {
			cue = strings.ToLower(cue)
			i := strings.Index(text[offset:], cue)
			if i < 0 || cue == "" {
				continue
			}
			i += offset
			if i < start || (i == start && i+len(cue) > end) {
				start, end = i, i+len(cue)
			}
		}
		if end == 0 {
			return false
		}
		if !negation.MatchString(strings.TrimRightFunc(text[:start], unicode.IsSpace)) {
			return true
		}
		offset = end
	}
	return false
}

func matchesStatus(text string, exc types.PolicyException) bool {
	c := conditions[exc.RequiredPolarity]
	if len(exc.RequiredStatusCues) > 0 {
		c.required = exc.RequiredStatusCues
	}
	if len(exc.ExcludedStatusCues) > 0 {
		c.excluded = exc.ExcludedStatusCues
	}
	return !containsStatus(text, c.excluded) && (len(c.required) == 0 || containsStatus(text, c.required))
}

func matchesTopic(text string, words []string, allowSuffix bool) bool {
	for _, word := range words {
		word = strings.ToLower(word)
		if strings.Contains(text, word) {
			return true
		}
		for _, synonym := range topicSynonyms[word] {
			if strings.Contains(text, synonym) {
				return true
			}
		}
		if !longCJK.MatchString(word) {
			continue
		}
		runes := []rune(word)
		first := ""
		for i := 1; i < len(runes); i++ {
			pair := string(runes[i-1 : i+1])
			if strings.Contains(text, pair) {
				if (first != "" && pair != first) || (allowSuffix && i == len(runes)-1) {
					return true
				}
				first = pair
			}
		}
	}
	return false
}

func literalMatches(text string, words []string) []string {
	var found []string
	for _, word := range words {
		word = strings.ToLower(word)
		if strings.Contains(text, word) {
			found = append(found, word)
		}
	}
	return found
}

// Only a more specific, literal topic can override all matching exclusions.
func overridesExclusions(text string, keywords, excluded []string) bool {
	for _, keyword := range literalMatches(text, keywords) {
		if !slices.ContainsFunc(excluded, func(x string) bool {
			return x == keyword || !strings.Contains(keyword, x)
		}) {
			return true
		}
	}
	return false
}

func (e *Engine) DecideRoute(delta types.MatterDelta, nowMs int64) (types.ActionRoute, types.PolicyRule) {
	rule := e.ActiveRule(nowMs)
	switch delta.ChangeKind {
	case types.ChangeNoiseFolded, types.ChangeUnchanged, types.ChangeStaleIgnored, types.ChangeConflict:
		return types.RouteIgnore, rule
	}
	if rule.Scope != "*" && rule.Scope != delta.Scope {
		return types.RouteNotify, rule
	}

	text := strings.ToLower(delta.MatterKey + " " + delta.NewSummary)
	statusText := text + " " + string(delta.ChangeKind)
	excluded := literalMatches(text, rule.ExcludedKeywords)
	covered, conditional := false, false
	var unconditional types.ActionRoute
	for _, exc := range rule.Exceptions {
		statusOK := matchesStatus(statusText, exc)
		if len(exc.Keywords) > 0 {
			if !matchesTopic(text, exc.Keywords, exc.RequiredPolarity != "" && statusOK) {
				continue
			}
			covered = true
		}
		if exc.KindPrefix != "topic.ast" && !strings.HasPrefix(delta.KindTag, exc.KindPrefix) {
			continue
		}
		if len(excluded) > 0 && !overridesExclusions(text, exc.Keywords, excluded) {
			continue
		}
		// A scoped predicate takes priority over urgency and focus, even if it fails.
		if exc.RequiredPolarity != "" || len(exc.RequiredStatusCues) > 0 ||
			len(exc.ExcludedStatusCues) > 0 || len(exc.ExcludeKeywords) > 0 {
			conditional = true
			if statusOK && len(literalMatches(text, exc.ExcludeKeywords)) == 0 {
				return exc.Action, rule
			}
		} else if unconditional == "" {
			unconditional = exc.Action
		}
	}
	if !conditional && unconditional != "" {
		return unconditional, rule
	}
	if len(excluded) > 0 {
		return types.RouteIgnore, rule
	}
	if !covered && !conditional && matchesTopic(text, rule.FocusKeywords, false) {
		return types.RouteNotify, rule
	}
	return rule.DefaultAction, rule
}
