package gateway

import (
	"context"
	"encoding/json"
	"errors"
	"slices"
	"testing"
)

func TestMockPrefillDecodeAndContinuation(t *testing.T) {
	b := NewMockBackend("mock", 500)
	req := DefaultRequest()
	req.Purpose, req.RequestID, req.UserPrompt = "digest", "m1", "- 荷花池荷叶调查\n- 储物柜明日检修"
	interruptAt := func(tick int64) *PreemptedStreamError {
		t.Helper()
		abort := make(chan struct{})
		clock := int64(0)
		_, err := b.Generate(context.Background(), req, 0, func() int64 {
			clock++
			if clock == tick {
				close(abort)
			}
			return clock
		}, abort, "", 1)
		var interrupted *PreemptedStreamError
		if !errors.As(err, &interrupted) {
			t.Fatalf("tick %d, expected preemption, got %v", tick, err)
		}
		u := interrupted.PartialUsage
		if u.Status != "preempted" || u.UsageSource != "mock_simulated" || u.AbortRequestedMs == nil || u.StreamClosedMs == nil ||
			*u.AbortRequestedMs > *u.StreamClosedMs || u.PromptTokens != EstimateTokens(req.UserPrompt)+9 {
			t.Fatalf("bad partial usage %+v", u)
		}
		return interrupted
	}
	pre := interruptAt(1)
	if pre.PartialUsage.CompletionTokens != 0 || pre.PartialText != "" || pre.PartialUsage.FirstMeaningfulTokenMs != nil {
		t.Fatalf("prefill %+v", *pre)
	}
	dec := interruptAt(2)
	if dec.PartialUsage.CompletionTokens != 1 || dec.PartialText != "【" || dec.PartialUsage.FirstTokenMs != 2 {
		t.Fatalf("decode %+v", *dec)
	}
	res, err := b.Generate(context.Background(), req, 5, func() int64 { return 6 }, nil, dec.PartialText, 2)
	if err != nil || res.Text != "【稍后汇总】荷花池荷叶调查；储物柜明日检修" || res.Usage.Status != "resumed_ok" ||
		res.Usage.Attempt != 2 || res.Usage.UncachedPromptTokens() != 4 || res.Usage.PromptTokens != dec.PartialUsage.PromptTokens+EstimateTokens(dec.PartialText) {
		t.Fatalf("resume %+v err=%v", res, err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	res, err = b.Generate(ctx, req, 5, func() int64 { return 6 }, nil, "", 1)
	if !errors.Is(err, context.Canceled) || res.Usage.Status != "cancelled" || res.Usage.CompletionTokens != 0 {
		t.Fatalf("cancel %+v err=%v", res, err)
	}
}

func TestMockPromptDrivenResponses(t *testing.T) {
	for _, tc := range []struct{ purpose, prompt, want string }{
		{"signal_matter", "旧状态: 10:00\n新状态：练习课 15:00 | 证据: ref#123", "练习课 15:00"},
		{"signal_direct", "内容：收到！\n证据：ref#223", `{"action":"ignore"}`},
		{"signal_direct", "内容: 游园活动预告\n证据: ref#991", `{"action":"digest"}`},
		{"signal_batch", "- [ev#013] 设备校验失败 (ref=ref#010)\n- [ev#012] 好的", "设备校验失败"},
		{"chat_qa", "- [abc] 白银小组 16:30\n- [def] 青铜小组 12:00\n用户提问：青铜小组几点？", "青铜小组 12:00"},
	} {
		got := mockResponse(GenerationRequest{Purpose: tc.purpose, UserPrompt: tc.prompt})
		if got != tc.want {
			t.Errorf("%s got %q, want %q", tc.purpose, got, tc.want)
		}
	}
	var rule struct {
		TTL      int      `json:"ttl_minutes"`
		Polarity string   `json:"condition_polarity"`
		Default  string   `json:"default_route"`
		Topics   []string `json:"notify_topics"`
	}
	reply := mockResponse(GenerationRequest{Purpose: "policy_compile", UserPrompt: "用户指令: 半小时内只提醒我水压异常，其他静默"})
	if err := json.Unmarshal([]byte(reply), &rule); err != nil || rule.Polarity != "failure" || rule.Default != "silent_record" || rule.TTL != 30 || !slices.Equal(rule.Topics, []string{"水压"}) {
		t.Fatalf("invalid policy %s err=%v", reply, err)
	}
}

func TestMockSemanticRevisionsAndSources(t *testing.T) {
	var response struct {
		Operations []struct {
			Op       string
			Key      string `json:"matter_key"`
			Time     string `json:"scheduled_time"`
			Location string
			Sources  []string `json:"source_event_ids"`
		}
	}
	reply := mockResponse(GenerationRequest{Purpose: "semantic_extract", UserPrompt: `- key=music:practice | title=琴室预约 | time=
【新到达信号(3条)】:
- [id=ev#031 | seq=1] 琴室预约取消
- [id=ev#032 | seq=2] 收到
- [id=ev#033 | seq=3] 琴室预约重开，从9:30改至下午四点半，地点：东厅`})
	if err := json.Unmarshal([]byte(reply), &response); err != nil || len(response.Operations) != 2 {
		t.Fatalf("invalid operations %s err=%v", reply, err)
	}
	a, b := response.Operations[0], response.Operations[1]
	if a.Op != "cancel" || b.Op != "reopen" || a.Key != "music:practice" || a.Key != b.Key || b.Time != "16:30" || b.Location != "东厅" ||
		!slices.Equal(a.Sources, []string{"ev#031"}) || !slices.Equal(b.Sources, []string{"ev#033"}) {
		t.Fatalf("incorrect revisions %s", reply)
	}
}

func TestMockOutputBudget(t *testing.T) {
	b := NewMockBackend("mock", 1000)
	req := DefaultRequest()
	req.Purpose, req.UserPrompt = "signal_matter", "新状态：荷花池荷叶调查"
	for _, tc := range []struct {
		maxTokens    int
		prefix, want string
	}{{1, "", "荷"}, {5, "荷花池荷", "荷花池荷叶"}} {
		req.MaxTokens = tc.maxTokens
		result, err := b.Generate(context.Background(), req, 0, func() int64 { return 1 }, nil, tc.prefix, 1)
		if err != nil || result.Text != tc.want || result.Usage.CompletionTokens != 1 {
			t.Errorf("result=%+v err=%v", result, err)
		}
	}
}
