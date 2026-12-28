package gateway

import (
	"context"
	"encoding/json"
	"fmt"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/xiaoxiaoniu1/modelscope51-personal-agent/go-daemon/internal/types"
)

// MockBackend simulates service time from the actual prompt and synthesized reply.
type MockBackend struct {
	ModelID      string
	Speedup      float64
	Capabilities types.BackendCapabilities
}

func NewMockBackend(modelID string, speedup float64) *MockBackend {
	return &MockBackend{ModelID: modelID, Speedup: max(0.1, speedup), Capabilities: types.BackendCapabilities{
		SupportsStreamAbort: true, SupportsContinueFinalMessage: true,
		SupportsPrefixCacheStats: true, SupportsGuidedJSON: true,
	}}
}

func (b *MockBackend) BackendCapabilities() types.BackendCapabilities { return b.Capabilities }
func (b *MockBackend) ModelName() string                              { return b.ModelID }

func (b *MockBackend) Generate(ctx context.Context, req GenerationRequest, submittedMs int64, nowMsFn func() int64,
	abortCh <-chan struct{}, assistantPrefix string, attempt int) (GenerationResult, error) {
	started := nowMsFn()
	if !b.Capabilities.SupportsStreamAbort {
		abortCh = nil
	}
	if !b.Capabilities.SupportsContinueFinalMessage || !req.AllowPrefixResume || req.JSONSchema != nil {
		assistantPrefix = ""
	}
	u := types.UsageRecord{
		TraceID: req.TraceID, RequestID: req.RequestID, Attempt: attempt, Purpose: req.Purpose,
		Lane: req.Lane, ModelID: b.ModelID, UsageSource: "mock_simulated", SubmittedMs: submittedMs,
		ExecStartedMs: &started, Status: "ok", PromptTokens: EstimateTokens(req.SystemPrompt) + EstimateTokens(req.UserPrompt) + 8,
	}
	baseMs := 35.0
	prefixTokens := 0
	if assistantPrefix != "" {
		prefixTokens = EstimateTokens(assistantPrefix)
		u.PromptTokens += prefixTokens
		u.CachedTokens = u.PromptTokens - 4
		u.Status = "resumed_ok"
		baseMs *= 0.35
	}
	reply := strings.TrimPrefix(mockResponse(req), assistantPrefix)
	target := max(1, min(req.MaxTokens-prefixTokens, EstimateTokens(reply)))
	interrupted := func(ms float64) bool {
		timer := time.NewTimer(time.Duration(ms * float64(time.Millisecond) / b.Speedup))
		defer timer.Stop()
		select {
		case <-ctx.Done():
		case <-abortCh:
		case <-timer.C:
			// Even at high simulation speeds a pending interrupt wins a timer tie.
			select {
			case <-abortCh:
			default:
				return ctx.Err() != nil
			}
		}
		return true
	}

	stopped := interrupted(baseMs + 0.45*float64(u.UncachedPromptTokens()))
	if !stopped {
		first := nowMsFn()
		u.FirstTokenMs, u.FirstMeaningfulTokenMs = first, &first
		u.CompletionTokens = 1
		for u.CompletionTokens < target {
			step := min(6, target-u.CompletionTokens)
			if stopped = interrupted(float64(step) * 1000 / 55); stopped {
				break
			}
			u.CompletionTokens += step
		}
	}
	if stopped {
		requested := nowMsFn()
		u.AbortRequestedMs = &requested
	}
	u.DoneMs = nowMsFn()
	if u.FirstMeaningfulTokenMs == nil {
		u.FirstTokenMs = u.DoneMs
	}
	// Match EstimateTokens' 3.6 non-CJK characters per token, without the billing floor.
	budget := u.CompletionTokens * 18
	for i, r := range reply {
		if r >= '\u4e00' && r <= '\u9fff' {
			budget -= 18
		} else {
			budget -= 5
		}
		if budget < 0 {
			reply = reply[:i]
			break
		}
	}
	if stopped {
		closed := u.DoneMs
		u.StreamClosedMs = &closed
		if err := ctx.Err(); err != nil {
			u.Status = "cancelled"
			return GenerationResult{Usage: u}, err
		}
		u.Status = "preempted"
		return GenerationResult{}, &PreemptedStreamError{PartialText: assistantPrefix + reply, PartialUsage: u}
	}
	return GenerationResult{Text: assistantPrefix + reply, Usage: u}, nil
}

const (
	mockFailure = `失败|故障|异常|报错|告警|报警|泄漏|超标|离线|超时|退出|\bfail(?:ed)?\b|error|exited|out of memory`
	mockSuccess = `成功|通过|恢复正常|已解决|正常运行|passed|succeeded`
	mockAssign  = `改到|改至|改为|换到|移至|迁至|提前|推迟|延后|确认在|定在|定于|设在|最终改为|恢复为|重新开放|变更为|调整至|调整为|更新为|请于|请在|窗口定在|挪到|改在`
	mockChange  = `取消|作废|重开|重新安排|恢复|改回|调整|变更|延误|` + mockAssign
)

var (
	mockUrgent      = regexp.MustCompile(`(?i)` + mockFailure + `|` + mockChange + `|\boom|killed|崩溃|漏水|超限|急用|加急|紧急|urgent|半小时内|尽快|立即|马上|限时|务必|急需|截止|取件`)
	mockAck         = regexp.MustCompile(`(?i)^(?:收到|好的|好滴|明白|了解|ok|okay|\+1|1+|👌|👍|收到谢谢|好的收到)?[！!。.~～\s]*$`)
	mockTitlePrefix = regexp.MustCompile(`^(?:(?:消息中心|实时动态|提醒|更正|通知|转发)[\s•·|:：-]*)+`)
	mockLinePrefix  = regexp.MustCompile(`^\s*[-*]?\s*(?:\[[^]]*\]\s*)?`)
	mockEvidence    = regexp.MustCompile(`\|\s*证据[:：]|\((?:ref|status|evidence)=`)
	mockSummary     = regexp.MustCompile(`(?s)^.*新状态[:：]`)
	mockContent     = regexp.MustCompile(`(?s)^.*内容[:：]|\n证据[:：].*$`)
	mockQuestion    = regexp.MustCompile(`(?s)^.*用户提问[:：]`)
	mockClause      = regexp.MustCompile(`[，,；;？?。]`)
	mockTerms       = regexp.MustCompile(`[a-z0-9]+|[\p{Han}]+`)
)

func mockFact(line string) string {
	line = mockLinePrefix.ReplaceAllString(line, "")
	line = strings.TrimSpace(mockEvidence.Split(line, 2)[0])
	return mockTitlePrefix.ReplaceAllString(line, "")
}

func mockResponse(req GenerationRequest) string {
	text := req.UserPrompt
	switch req.Purpose {
	case "policy_compile", "policy_parse":
		data, _ := json.Marshal(mockPolicy(text))
		return string(data)
	case "semantic_extract":
		data, _ := json.Marshal(map[string]any{"operations": mockOperations(text)})
		return string(data)
	case "signal_matter":
		return mockFact(mockSummary.ReplaceAllString(text, ""))
	}
	var items []string
	for _, line := range strings.Split(text, "\n") {
		if strings.HasPrefix(strings.TrimSpace(line), "- ") {
			items = append(items, mockFact(line))
		}
	}
	switch req.Purpose {
	case "chat_qa":
		return mockAnswer(items, mockQuestion.ReplaceAllString(text, ""))
	case "digest", "long_digest":
		if len(items) > 0 {
			text = strings.Join(items, "；")
		}
		return "【稍后汇总】" + text
	case "signal_direct", "signal_batch":
		if req.Purpose == "signal_direct" {
			items = []string{strings.TrimSpace(mockContent.ReplaceAllString(text, ""))}
		}
		var important []string
		action := `{"action":"ignore"}`
		for _, item := range items {
			if !mockAck.MatchString(item) {
				action = `{"action":"digest"}`
				if mockUrgent.MatchString(item) || mockTime(item) != "" {
					important = append(important, item)
				}
			}
		}
		if len(important) > 0 {
			return strings.Join(important, "；")
		}
		return action
	}
	return text
}

func mockTokens(text string) map[string]bool {
	words := map[string]bool{}
	for _, word := range mockTerms.FindAllString(strings.ToLower(text), -1) {
		if word[0] < 128 {
			words[word] = true
			continue
		}
		runes := []rune(word)
		for i := 1; i < len(runes); i++ {
			words[string(runes[i-1:i+1])] = true
		}
	}
	return words
}

func mockOverlap(query, terms map[string]bool) int {
	score := 0
	for term := range query {
		if terms[term] {
			score++
		}
	}
	return score
}

func mockAnswer(items []string, question string) string {
	terms := make([]map[string]bool, len(items))
	for i, item := range items {
		terms[i] = mockTokens(item)
	}
	var relevant []string
	for _, clause := range mockClause.Split(question, -1) {
		query := mockTokens(clause)
		best := 0
		var winners []string
		for i, item := range items {
			score := mockOverlap(query, terms[i])
			if score > best {
				best, winners = score, nil
			}
			if score == best && score > 0 {
				winners = append(winners, item)
			}
		}
		if !slices.ContainsFunc(winners, func(item string) bool { return slices.Contains(relevant, item) }) {
			relevant = append(relevant, winners...)
		}
	}
	if len(relevant) == 0 {
		return "暂无可确认的事项。"
	}
	return strings.Join(relevant, "；")
}

var (
	mockDuration  = regexp.MustCompile(`(\d+|半|一|两|二|三)\s*(小时|分钟)`)
	mockOther     = regexp.MustCompile(`[；。]|[，,]\s*(?:其他|其余|剩下|不|忽略)|其他消息`)
	mockDirective = regexp.MustCompile(`(?:提醒|通知|关注|打断)我?`)
	mockFailureRE = regexp.MustCompile("(?i)" + mockFailure)
	mockSuccessRE = regexp.MustCompile("(?i)" + mockSuccess)
	mockTopics    = regexp.MustCompile(`(?i)` + mockFailure + `|` + mockSuccess + `|变动|更新|消息|发生|出现|的时候|时才|用户指令|[\s、,，：:]+|以及|和|或`)
)

func mockPolicy(text string) map[string]any {
	ttl := 60
	if d := mockDuration.FindStringSubmatch(text); d != nil {
		num, err := strconv.ParseFloat(d[1], 64)
		if err != nil {
			num = map[string]float64{"半": .5, "一": 1, "两": 2, "二": 2, "三": 3}[d[1]]
		}
		if d[2] == "小时" {
			num *= 60
		}
		ttl = int(num)
	}
	focus := mockDirective.Split(mockOther.Split(text, 2)[0], 2)
	subject := strings.TrimSpace(focus[len(focus)-1])
	if subject == "" {
		subject = strings.TrimSuffix(focus[0], "才")
	}
	polarity := "any"
	if mockFailureRE.MatchString(subject) {
		polarity = "failure"
	} else if mockSuccessRE.MatchString(subject) {
		polarity = "success"
	}
	topics := []string{}
	for _, topic := range mockTopics.Split(subject, -1) {
		if topic != "" && topic != "时" && topic != "的" && !slices.Contains(topics, topic) {
			topics = append(topics, topic)
			if len(topics) == 6 {
				break
			}
		}
	}
	route := "digest"
	if strings.Contains(text, "忽略") {
		route = "ignore"
	} else if strings.Contains(text, "静默") {
		route = "silent_record"
	}
	return map[string]any{
		"ttl_minutes": ttl, "default_route": route, "notify_topics": topics,
		"condition_polarity": polarity, "allow_critical_override": !strings.ContainsAny(text, "只仅"),
	}
}

var (
	mockTimeIgnore  = regexp.MustCompile(`[（(][^）)]*原定[^）)]*[）)]|\d{1,2}:\d{2}:\d{2}|(?:周|星期)[一二三四五六日天]`)
	mockTimePattern = regexp.MustCompile(`([01]?\d|2[0-3])[:：]([0-5]\d)|(\d{1,2}|[零一二两三四五六七八九十]{1,3})\s*[点點](?:\s*(半|\d{1,2}|[零一二三四五六七八九十]{1,3})\s*分?)?`)
	mockPeriod      = regexp.MustCompile(`(?i)(下午|傍晚|今晚|晚上|\bpm\b)|上午|早上|清晨|\bam\b|[。！？；;\n]`)
	mockTransition  = regexp.MustCompile(`还是|恢复到|` + mockAssign)
	mockDigits      = strings.NewReplacer("零", "0", "一", "1", "二", "2", "两", "2", "三", "3", "四", "4", "五", "5", "六", "6", "七", "7", "八", "8", "九", "9", "半", "30")
)

func mockTimeNumber(text string) int {
	tens, units, ok := strings.Cut(mockDigits.Replace(text), "十")
	n, _ := strconv.Atoi(tens)
	if !ok {
		return n
	}
	m, _ := strconv.Atoi(units)
	return max(1, n)*10 + m
}

func mockTime(text string) string {
	text = mockTimeIgnore.ReplaceAllString(text, " ")
	previous, pm, result := 0, false, ""
	transition := mockTransition.FindStringIndex(text)
	for _, hit := range mockTimePattern.FindAllStringIndex(text, -1) {
		// Don't extract fragments of invalid times or longer numeric identifiers.
		if hit[0] > 0 && text[hit[0]-1] >= '0' && text[hit[0]-1] <= '9' ||
			hit[1] < len(text) && text[hit[1]] >= '0' && text[hit[1]] <= '9' {
			continue
		}
		for _, period := range mockPeriod.FindAllStringSubmatch(text[previous:hit[0]], -1) {
			pm = period[1] != ""
		}
		previous = hit[1]
		t := mockTimePattern.FindStringSubmatch(text[hit[0]:hit[1]])
		h, m := mockTimeNumber(t[1]+t[3]), mockTimeNumber(t[2]+t[4])
		if h > 23 || m > 59 {
			continue
		}
		if pm && h >= 1 && h <= 11 {
			h += 12
		}
		if result == "" || transition != nil && hit[0] >= transition[1] {
			result = fmt.Sprintf("%02d:%02d", h, m)
		}
	}
	return result
}

var (
	mockHeader      = regexp.MustCompile(`【新到达信号[^】\n]*】[:：]?`)
	mockGraph       = regexp.MustCompile(`key=(\S+).*?title=([^|\n]+)`)
	mockSource      = regexp.MustCompile(`(?:id=|\[)(ev#\d+)`)
	mockPR          = regexp.MustCompile(`(?i)(?:PR|Pull Request)\s*#?\s*(\d+)`)
	mockOrder       = regexp.MustCompile(`(?i)(订单号?|运单|预约号)\s*[:：#]?\s*([a-z0-9-]*\d[a-z0-9-]*)`)
	mockCode        = regexp.MustCompile(`[A-Za-z]{1,3}\d{2,}`)
	mockTravel      = regexp.MustCompile(`航班|登机|列车|高铁|车次|检票|站台`)
	mockTitleEnd    = regexp.MustCompile(`(?i)` + mockChange + `|` + mockFailure + `|` + mockSuccess + `|\d{1,2}[:：]|[，。|：:]`)
	mockTitleSuffix = regexp.MustCompile(`(?:提醒|更正|通知|转发)+$`)
	mockOperation   = regexp.MustCompile(`取消|不开了|重开|重新开放|重新安排|恢复预约|恢复举办|恢复开会|改回|恢复为|还是|作废`)
	mockNoticeCue   = regexp.MustCompile(`(?i)` + mockFailure + `|` + mockSuccess + `|` + mockChange)
	mockPlace       = regexp.MustCompile(`(?:登机口|检票口|站台|诊室|窗口|候诊区|取件柜|自提柜|会议室|地点|位置)\s*(?:由|从|已)?\s*(?:调整|变更|更改|恢复|改|还是)?[到至为回：: ]*([A-Za-z0-9-]+)` +
		`|([A-Za-z]?\d+[A-Za-z]?)\s*(?:号(?:站台|诊室|窗口|会议室|检票口|登机口)|诊室|会议室)` +
		`|(?:改[到至为回]|调整[至为]|恢复[至为]|还是|请到)\s*([A-Za-z]+\d+[A-Za-z]?)`)
	mockNamedPlace = regexp.MustCompile(`(?:地点|位置|门店|改到|改至|换到|移至|迁至|设在|定在|改在|请到|前往)\s*[:：]?\s*([\p{Han}A-Za-z0-9_-]{2,16}?)(?:领取|集合|开会|办理|就诊|取件|$|[\s，,。！!；;|])`)
)

func mockIdentity(fact string, known map[string]string) (key, title string) {
	// Prefer a shared identifier; otherwise require an unambiguous title match.
	query := mockTokens(fact)
	best, tied := 0.0, false
	for name, id := range known {
		score := 0.0
		if code := mockCode.FindString(id + " " + name); code != "" && query[strings.ToLower(code)] {
			score = 2
		} else {
			terms := mockTokens(name)
			score = float64(mockOverlap(query, terms)) / float64(max(1, len(terms)))
		}
		if score > best || score == best && len(name) > len(title) {
			best, tied, key, title = score, false, id, name
		} else if score == best && len(name) == len(title) {
			tied = true
		}
	}
	if best >= 0.6 && !tied {
		return key, title
	}
	if m := mockPR.FindStringSubmatch(fact); m != nil {
		return "ci:pr-" + m[1], m[0]
	}
	if m := mockOrder.FindStringSubmatch(fact); m != nil {
		kind := "order:"
		if m[1] == "预约号" {
			kind = "appointment:"
		}
		return kind + strings.ToLower(m[2]), m[0]
	}
	if code := mockCode.FindString(fact); code != "" && mockTravel.MatchString(fact) {
		kind := "train:"
		if strings.Contains(fact, "航班") || strings.Contains(fact, "登机") {
			kind = "flight:"
		}
		return kind + strings.ToLower(code), code
	}
	title = strings.TrimSuffix(strings.TrimSpace(mockTitleEnd.Split(fact, 2)[0]), "已")
	title = strings.TrimSpace(mockTitleSuffix.ReplaceAllString(title, ""))
	if title == "" {
		title = fact
	}
	runes := []rune(title)
	title = string(runes[:min(16, len(runes))])
	return fmt.Sprintf("topic:%x", strings.ToLower(title)), title
}

func mockLocation(fact, key string) string {
	var loc string
	for _, match := range mockPlace.FindAllStringSubmatch(fact, -1) {
		loc = match[1] + match[2] + match[3]
	}
	if loc == "" {
		for _, m := range mockNamedPlace.FindAllStringSubmatch(fact, -1) {
			if _, err := strconv.Atoi(m[1]); err != nil && mockTime(m[1]) == "" {
				loc = m[1]
			}
		}
	}
	if loc != "" && (strings.Contains(fact, "登机口") || strings.HasPrefix(key, "flight:")) {
		loc = "登机口" + loc
	}
	return loc
}

func mockNotification(fact, title, scheduled, location string) string {
	runes := []rune(fact)
	if len(runes) <= 35 {
		return fact
	}
	cues := mockNoticeCue.FindAllString(fact, -1)
	if len(cues) == 0 && scheduled == "" && location == "" {
		return string(runes[:35])
	}
	parts := []string{title}
	for _, cue := range append(cues, scheduled, location) {
		if cue != "" && !slices.Contains(parts, cue) {
			parts = append(parts, cue)
		}
	}
	return strings.Join(parts, " ")
}

func mockOperations(text string) []map[string]any {
	known := map[string]string{}
	if header := mockHeader.FindStringIndex(text); header != nil {
		for _, m := range mockGraph.FindAllStringSubmatch(text[:header[0]], -1) {
			known[strings.TrimSpace(m[2])] = m[1]
		}
		text = text[header[1]:]
	}
	ops := []map[string]any{}
	for _, line := range strings.Split(text, "\n") {
		fact := mockFact(line)
		if mockAck.MatchString(fact) {
			continue
		}
		sources := []string{}
		if m := mockSource.FindStringSubmatch(line); m != nil {
			sources = append(sources, m[1])
		}
		key, title := mockIdentity(fact, known)
		known[title] = key
		op, urgency := "upsert", "normal"
		for _, cue := range mockOperation.FindAllString(fact, -1) {
			switch cue {
			case "取消", "不开了":
				op = "cancel"
			case "改回", "恢复为", "还是", "作废":
				op = "revert"
			default:
				op = "reopen"
			}
		}
		if mockUrgent.MatchString(fact) {
			urgency = "critical"
		}
		scheduled, location := mockTime(fact), mockLocation(fact, key)
		ops = append(ops, map[string]any{
			"op": op, "matter_key": key, "title": title, "scheduled_time": scheduled, "location": location,
			"urgency": urgency, "notify_text": mockNotification(fact, title, scheduled, location), "source_event_ids": sources,
		})
	}
	return ops
}
