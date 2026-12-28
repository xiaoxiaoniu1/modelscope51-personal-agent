package gateway

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"
	"unicode"

	"github.com/xiaoxiaoniu1/modelscope51-personal-agent/go-daemon/internal/types"
)

type Backend interface {
	Generate(ctx context.Context, req GenerationRequest, submittedMs int64, nowMsFn func() int64,
		abortCh <-chan struct{}, assistantPrefix string, attempt int) (GenerationResult, error)
}

type PreemptedStreamError struct {
	PartialText  string
	PartialUsage types.UsageRecord
}

func (*PreemptedStreamError) Error() string { return "background generation preempted" }

type OpenAIBackend struct {
	BaseURL, ModelID, APIKey string
	Capabilities             types.BackendCapabilities
	Client                   *http.Client
}

func NewOpenAIBackend(baseURL, modelID, apiKey, profile string) (*OpenAIBackend, error) {
	switch profile {
	case "vllm", "polystrata", "llamacpp", "generic_openai":
	default:
		return nil, fmt.Errorf("unknown backend profile %q", profile)
	}
	return &OpenAIBackend{
		BaseURL: strings.TrimRight(baseURL, "/"), ModelID: modelID, APIKey: apiKey,
		Client: &http.Client{Timeout: 60 * time.Second},
		Capabilities: types.BackendCapabilities{
			SupportsStreamAbort: true, SupportsPrefixCacheStats: true, SupportsGuidedJSON: true,
			SupportsContinueFinalMessage: profile == "vllm", SupportsChatTemplateKwargs: profile == "vllm",
		},
	}, nil
}

func (b *OpenAIBackend) BackendCapabilities() types.BackendCapabilities { return b.Capabilities }
func (b *OpenAIBackend) ModelName() string                              { return b.ModelID }

func (b *OpenAIBackend) payload(req GenerationRequest, prefix string) ([]byte, error) {
	messages := []map[string]string{
		{"role": "system", "content": req.SystemPrompt},
		{"role": "user", "content": req.UserPrompt},
	}
	payload := map[string]any{
		"model": b.ModelID, "max_tokens": req.MaxTokens, "temperature": req.Temperature,
		"stream": true, "stream_options": map[string]bool{"include_usage": true},
	}
	if b.Capabilities.SupportsChatTemplateKwargs {
		payload["chat_template_kwargs"] = map[string]bool{"enable_thinking": false}
	}
	if prefix != "" {
		messages = append(messages, map[string]string{"role": "assistant", "content": prefix})
		payload["max_tokens"] = max(1, req.MaxTokens-EstimateTokens(prefix))
		payload["continue_final_message"] = true
		payload["add_generation_prompt"] = false
	}
	if req.JSONSchema != nil {
		payload["response_format"] = map[string]any{"type": "json_schema", "json_schema": req.JSONSchema}
	}
	payload["messages"] = messages
	return json.Marshal(payload)
}

// Keep the raw completion for token accounting. A delimiter may span frames,
// including a final, incomplete frame when preempted.
type streamText struct {
	raw, visible strings.Builder
	pending      string
	thinking     bool
}

func (s *streamText) append(content string) {
	s.raw.WriteString(content)
	content = s.pending + content
	s.pending = ""
	for content != "" {
		tag := "<think>"
		if s.thinking {
			tag = "</think>"
		}
		part, rest, found := strings.Cut(content, tag)
		if !found {
			if i := strings.LastIndexByte(part, '<'); i >= 0 && strings.HasPrefix(tag, part[i:]) {
				s.pending, part = part[i:], part[:i]
			}
		}
		if !s.thinking {
			s.visible.WriteString(part)
		}
		if found {
			s.thinking = !s.thinking
		}
		content = rest
	}
}

func hasMeaningfulText(text string) bool {
	text = strings.ToLower(text)
next:
	for {
		text = strings.TrimLeftFunc(text, func(r rune) bool { return unicode.IsSpace(r) || unicode.IsPunct(r) })
		for _, filler := range []string{"好的", "嗯", "当然", "让我看看", "okay", "ok", "sure"} {
			if strings.HasPrefix(filler, text) { // Also withhold split fillers.
				return false
			}
			if strings.HasPrefix(text, filler) {
				text = text[len(filler):]
				continue next
			}
		}
		return true
	}
}

type sseFrame struct {
	ID      string
	Choices []struct {
		Delta        struct{ Content string }
		FinishReason string `json:"finish_reason"`
	}
	Usage struct {
		Prompt     int `json:"prompt_tokens"`
		Completion int `json:"completion_tokens"`
		Details    struct {
			Cached int `json:"cached_tokens"`
		} `json:"prompt_tokens_details"`
	}
	Error json.RawMessage
}

func (s *streamText) read(ctx context.Context, body io.Reader, usage *types.UsageRecord, now func() int64) error {
	scanner := bufio.NewScanner(body)
	scanner.Buffer(make([]byte, 4096), 1<<20)
	visible, done := false, false
	finish := ""
	for scanner.Scan() {
		if err := ctx.Err(); err != nil {
			return err
		}
		data, ok := strings.CutPrefix(strings.TrimSpace(scanner.Text()), "data:")
		data = strings.TrimSpace(data)
		if !ok || data == "" {
			continue
		}
		if data == "[DONE]" {
			done = true
			break
		}
		var frame sseFrame
		if err := json.Unmarshal([]byte(data), &frame); err != nil {
			return fmt.Errorf("decode SSE data: %w", err)
		}
		if len(frame.Error) != 0 && string(frame.Error) != "null" {
			return fmt.Errorf("upstream generation failed")
		}
		if frame.ID != "" {
			usage.ServerRequestID = frame.ID
		}
		if u := frame.Usage; u.Prompt > 0 {
			usage.PromptTokens, usage.CompletionTokens = u.Prompt, u.Completion
			usage.CachedTokens, usage.UsageSource = u.Details.Cached, "server_reported"
		}
		if len(frame.Choices) == 0 {
			continue
		}
		if reason := frame.Choices[0].FinishReason; reason != "" {
			finish = reason
		}
		if frame.Choices[0].Delta.Content == "" {
			continue
		}
		s.append(frame.Choices[0].Delta.Content)
		if usage.FirstMeaningfulTokenMs == nil && strings.TrimSpace(s.visible.String()) != "" {
			t := now()
			if !visible {
				visible, usage.FirstTokenMs = true, t
			}
			if hasMeaningfulText(s.visible.String()) {
				usage.FirstMeaningfulTokenMs = &t
			}
		}
	}
	if err := scanner.Err(); err != nil {
		return err
	}
	if finish != "" && finish != "stop" {
		return fmt.Errorf("incomplete upstream generation: %s", finish)
	}
	if !done && finish == "" {
		return io.ErrUnexpectedEOF
	}
	return nil
}

func (b *OpenAIBackend) Generate(ctx context.Context, req GenerationRequest, submittedMs int64,
	nowMsFn func() int64, abortCh <-chan struct{}, assistantPrefix string, attempt int) (GenerationResult, error) {
	if !b.Capabilities.SupportsStreamAbort {
		abortCh = nil
	}
	if !b.Capabilities.SupportsContinueFinalMessage || !req.AllowPrefixResume || req.JSONSchema != nil {
		assistantPrefix = ""
	}
	payload, err := b.payload(req, assistantPrefix)
	if err != nil {
		return GenerationResult{}, err
	}
	attemptCtx, cancelAttempt := context.WithCancel(ctx)
	defer cancelAttempt()
	httpReq, err := http.NewRequestWithContext(attemptCtx, http.MethodPost,
		b.BaseURL+"/chat/completions", bytes.NewReader(payload))
	if err != nil {
		return GenerationResult{}, err
	}
	httpReq.Header.Set("Content-Type", "application/json")
	httpReq.Header.Set("Authorization", "Bearer "+b.APIKey)
	start := nowMsFn()
	usage := types.UsageRecord{
		TraceID: req.TraceID, RequestID: req.RequestID, Purpose: req.Purpose, Lane: req.Lane,
		ModelID: b.ModelID, Attempt: attempt, SubmittedMs: submittedMs, ExecStartedMs: &start,
		UsageSource: "tokenizer_estimated", Status: "ok", RecoveryAction: types.RecoveryNone,
	}

	// The watcher owns Close. Cancellation must happen *before* waiting for
	// headers so even a prefill blocked inside Client.Do yields the slot.
	body := make(chan io.ReadCloser, 1)
	readDone, closed := make(chan struct{}), make(chan struct{})
	var requested *int64
	go func() {
		defer func() {
			if stream := <-body; stream != nil {
				stream.Close()
			}
			close(closed)
		}()
		select {
		case <-abortCh:
		case <-ctx.Done():
		case <-readDone:
			// Give an already signalled abort priority over a concurrent EOF.
			select {
			case <-abortCh:
			default:
				return
			}
		}
		t := nowMsFn()
		requested = &t
		cancelAttempt()
	}()
	var text streamText
	resp, err := b.Client.Do(httpReq)
	if err != nil {
		body <- nil
	} else {
		body <- resp.Body
		if resp.StatusCode < 200 || resp.StatusCode >= 300 {
			err = fmt.Errorf("upstream HTTP status %d", resp.StatusCode)
		} else {
			err = text.read(attemptCtx, resp.Body, &usage, nowMsFn)
		}
	}
	close(readDone)
	<-closed
	done := nowMsFn()
	usage.DoneMs = done
	if strings.TrimSpace(text.visible.String()) == "" {
		usage.FirstTokenMs = done
	}
	if usage.UsageSource == "tokenizer_estimated" {
		for _, msg := range []string{req.SystemPrompt, req.UserPrompt, assistantPrefix} {
			if msg != "" {
				usage.PromptTokens += EstimateTokens(msg)
			}
		}
		if text.raw.Len() > 0 {
			usage.CompletionTokens = EstimateTokens(text.raw.String())
		}
	}
	if requested != nil {
		usage.AbortRequestedMs, usage.StreamClosedMs = requested, &done
	} else if err == nil && !text.thinking {
		text.visible.WriteString(text.pending)
	}
	if err == nil && strings.TrimSpace(text.visible.String()) == "" {
		err = fmt.Errorf("upstream generation returned no text")
	}
	combined := assistantPrefix + text.visible.String()
	if requested != nil && ctx.Err() == nil {
		usage.Status = "preempted"
		return GenerationResult{}, &PreemptedStreamError{PartialText: combined, PartialUsage: usage}
	}
	if ctx.Err() != nil {
		usage.Status, err = "cancelled", ctx.Err()
	} else if err != nil {
		usage.Status = "error"
	} else if assistantPrefix != "" {
		usage.Status = "resumed_ok"
	}
	if err != nil {
		return GenerationResult{Usage: usage, Incomplete: true}, err
	}
	return GenerationResult{Text: strings.TrimSpace(combined), Usage: usage}, nil
}
