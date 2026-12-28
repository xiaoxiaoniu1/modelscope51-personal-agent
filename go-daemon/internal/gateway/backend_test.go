package gateway

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"sync/atomic"
	"testing"
	"time"
)

type pipeAttempt struct {
	peer    net.Conn
	abort   chan struct{}
	cancel  context.CancelFunc
	done    chan struct{}
	payload map[string]any
	result  GenerationResult
	err     error
}

func beginPipeAttempt(t *testing.T, profile string, req GenerationRequest, prefix string) *pipeAttempt {
	t.Helper()
	b, err := NewOpenAIBackend("http://upstream/v1/", "test-model", "test-key", profile)
	if err != nil {
		t.Fatal(err)
	}
	client, peer := net.Pipe()
	t.Cleanup(func() { peer.Close(); client.Close() })
	peer.SetDeadline(time.Now().Add(3 * time.Second))
	b.Client.Transport = &http.Transport{
		DialContext: func(context.Context, string, string) (net.Conn, error) { return client, nil },
	}
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	call := &pipeAttempt{peer: peer, abort: make(chan struct{}), cancel: cancel, done: make(chan struct{})}
	var tick atomic.Int64
	go func() {
		defer close(call.done)
		call.result, call.err = b.Generate(ctx, req, 0, func() int64 { return tick.Add(1) }, call.abort, prefix, 2)
	}()
	r, err := http.ReadRequest(bufio.NewReader(peer))
	if err != nil {
		t.Fatal(err)
	}
	defer r.Body.Close()
	if r.Method != "POST" || r.URL.Path != "/v1/chat/completions" || r.Header.Get("Authorization") != "Bearer test-key" {
		t.Fatalf("unexpected upstream request %v", r)
	}
	if err := json.NewDecoder(r.Body).Decode(&call.payload); err != nil {
		t.Fatal(err)
	}
	p := call.payload
	if p["model"] != "test-model" || p["stream"] != true || p["stream_options"].(map[string]any)["include_usage"] != true {
		t.Fatalf("invalid payload %v", p)
	}
	return call
}

func (c *pipeAttempt) send(t *testing.T, s string) {
	t.Helper()
	if _, err := io.WriteString(c.peer, s); err != nil {
		t.Fatal(err)
	}
}

func (c *pipeAttempt) wait(t *testing.T) {
	t.Helper()
	select {
	case <-c.done:
	case <-time.After(2 * time.Second):
		t.Fatal("generation is still blocked")
	}
}

const streamHeader = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n"

func TestOpenAIPreempt(t *testing.T) {
	for _, stage := range []string{"prefill", "decode"} {
		t.Run(stage, func(t *testing.T) {
			req := DefaultRequest()
			req.SystemPrompt, req.UserPrompt = "rules", "说明"
			c := beginPipeAttempt(t, "vllm", req, "")
			raw := ""
			if stage == "decode" {
				frames := streamHeader
				for _, token := range []string{"<thi", "nk>hidden", "</thi", "nk>好", "的，", "结果", "<think>hidden"} {
					raw += token
					frames += fmt.Sprintf("data: {\"id\":\"stream\",\"choices\":[{\"delta\":{\"content\":%q}}]}\n\n", token)
				}
				c.send(t, frames)
				// This separate write blocks until the reader asks for more bytes.
				c.send(t, ": ping\n\n")
			}
			start := time.Now()
			close(c.abort)
			c.wait(t)
			elapsed := time.Since(start)
			t.Logf("abort-to-return %d ns", elapsed.Nanoseconds())
			if elapsed >= 50*time.Millisecond {
				t.Fatalf("abort took %v", elapsed)
			}
			var intr *PreemptedStreamError
			if !errors.As(c.err, &intr) {
				t.Fatalf("expected preemption, got %v", c.err)
			}
			u := intr.PartialUsage
			if u.Status != "preempted" || u.AbortRequestedMs == nil || u.StreamClosedMs == nil ||
				*u.AbortRequestedMs > *u.StreamClosedMs || *u.StreamClosedMs != u.DoneMs || u.Attempt != 2 ||
				u.UsageSource != "tokenizer_estimated" || u.PromptTokens != 8 {
				t.Fatalf("incorrect preemption accounting %+v", u)
			}
			if stage == "prefill" {
				if intr.PartialText != "" || u.CompletionTokens != 0 || u.FirstMeaningfulTokenMs != nil || u.FirstTokenMs != u.DoneMs {
					t.Fatalf("unexpected prefill output %q %+v", intr.PartialText, u)
				}
			} else if intr.PartialText != "好的，结果" || u.ServerRequestID != "stream" || u.CompletionTokens != EstimateTokens(raw) ||
				u.FirstTokenMs != 2 || u.FirstMeaningfulTokenMs == nil || *u.FirstMeaningfulTokenMs != 4 {
				t.Fatalf("decode timing or output %q %+v", intr.PartialText, u)
			}
		})
	}
}

func TestOpenAIPrefixContinuation(t *testing.T) {
	req := DefaultRequest()
	prefix := "已经确认"
	c := beginPipeAttempt(t, "vllm", req, prefix)
	p := c.payload
	messages := p["messages"].([]any)
	last := messages[len(messages)-1].(map[string]any)
	if p["continue_final_message"] != true || p["add_generation_prompt"] != false ||
		p["max_tokens"] != float64(req.MaxTokens-EstimateTokens(prefix)) ||
		p["chat_template_kwargs"].(map[string]any)["enable_thinking"] != false ||
		len(messages) != 3 || last["role"] != "assistant" || last["content"] != prefix {
		t.Fatalf("bad continuation payload %v", p)
	}
	c.send(t, streamHeader+`data: {"id":"response","choices":[{"delta":{"content":"<think>hidden</think>时间。 "}}]}

data: {"choices":[],"usage":{"prompt_tokens":35,"completion_tokens":11,"prompt_tokens_details":{"cached_tokens":21}}}

data: [DONE]

`)
	c.wait(t)
	u := c.result.Usage
	if c.err != nil || c.result.Text != "已经确认时间。" || u.Status != "resumed_ok" ||
		u.ServerRequestID != "response" || u.UsageSource != "server_reported" || u.CachedTokens != 21 ||
		u.PromptTokens != 35 || u.UncachedPromptTokens() != 14 || u.CompletionTokens != 11 || u.TotalTokens() != 46 {
		t.Fatalf("unexpected generation %+v %v", c.result, c.err)
	}
}

func TestOpenAIFailedAttemptUsage(t *testing.T) {
	req := DefaultRequest()
	req.UserPrompt = "prompt"
	c := beginPipeAttempt(t, "vllm", req, "")
	c.cancel()
	c.wait(t)
	if !errors.Is(c.err, context.Canceled) || c.result.Usage.Status != "cancelled" || c.result.Usage.PromptTokens != 4 {
		t.Fatalf("missing cancelled attempt usage %+v %v", c.result, c.err)
	}
	c = beginPipeAttempt(t, "vllm", req, "")
	c.send(t, streamHeader+`data: {"choices":[{"delta":{"content":"start"}}]}
data: {bad frame}
`)
	c.wait(t)
	if c.err == nil || c.result.Usage.Status != "error" || c.result.Usage.CompletionTokens != 4 {
		t.Fatalf("missing failed attempt usage %+v %v", c.result, c.err)
	}
}

func TestOpenAITransportRestrictions(t *testing.T) {
	for _, profile := range []string{"vllm", "polystrata", "llamacpp", "generic_openai"} {
		t.Run(profile, func(t *testing.T) {
			req := DefaultRequest()
			if profile == "vllm" {
				req.JSONSchema = map[string]any{"name": "test"}
			}
			c := beginPipeAttempt(t, profile, req, "old")
			p := c.payload
			if p["continue_final_message"] != nil || len(p["messages"].([]any)) != 2 ||
				(profile != "vllm" && p["chat_template_kwargs"] != nil) ||
				(profile == "vllm" && p["response_format"].(map[string]any)["type"] != "json_schema") {
				t.Fatalf("unsupported continuation or bad schema %v", p)
			}
			c.send(t, streamHeader+`data: {"choices":[{"delta":{"content":"new"}}]}
data: [DONE]
`)
			c.wait(t)
			if c.err != nil || c.result.Text != "new" || c.result.Usage.Status != "ok" {
				t.Fatalf("unexpected result %+v %v", c.result, c.err)
			}
		})
	}
}

func TestOpenAIRequiresContentAndTermination(t *testing.T) {
	const delta = "data: {\"choices\":[{\"delta\":{\"content\":\"part\"}}]}\n"
	for _, body := range []string{"", "plain text", "data: [DONE]\n", delta,
		delta + "data: {\"error\":{\"message\":\"failed\"}}\ndata: [DONE]\n",
		delta + "data: {\"choices\":[{\"finish_reason\":\"length\"}]}\ndata: [DONE]\n"} {
		c := beginPipeAttempt(t, "vllm", DefaultRequest(), "")
		c.send(t, streamHeader+body)
		c.peer.Close()
		c.wait(t)
		if c.err == nil || !c.result.Incomplete || c.result.Text != "" || c.result.Usage.Status != "error" {
			t.Errorf("body=%q result=%+v error=%v", body, c.result, c.err)
		}
	}
	c := beginPipeAttempt(t, "vllm", DefaultRequest(), "")
	c.send(t, streamHeader+delta+"data: {\"choices\":[{\"finish_reason\":\"stop\"}]}\ndata: {\"usage\":{\"prompt_tokens\":7,\"completion_tokens\":1}}\n")
	c.peer.Close()
	c.wait(t)
	if c.err != nil || c.result.Incomplete || c.result.Text != "part" || c.result.Usage.CompletionTokens != 1 {
		t.Fatalf("finish without DONE: %+v err=%v", c.result, c.err)
	}
}
