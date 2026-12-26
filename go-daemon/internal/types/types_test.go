package types

import (
	"encoding/json"
	"slices"
	"testing"
)

func decode[T any](t *testing.T, raw string) T {
	t.Helper()
	var v T
	if err := json.Unmarshal([]byte(raw), &v); err != nil {
		t.Fatal(err)
	}
	return v
}

func checkFields(t *testing.T, v any, want map[string]string) {
	t.Helper()
	data, err := json.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	got := decode[map[string]json.RawMessage](t, string(data))
	for key, value := range want {
		if string(got[key]) != value {
			t.Errorf("%T.%s = %s, want %s", v, key, got[key], value)
		}
	}
}

func TestBackendAndRunDefaults(t *testing.T) {
	if !decode[BackendCapabilities](t, `{}`).SupportsStreamAbort ||
		decode[BackendCapabilities](t, `{"supports_stream_abort":false}`).SupportsStreamAbort {
		t.Fatal("an explicit capability must override the default")
	}
	if decode[RunMetadata](t, `{}`).ConfigJSON != "{}" {
		t.Fatal("missing config should default to an empty JSON object string")
	}
	checkFields(t, RunMetadata{}, map[string]string{"config_json": `"{}"`})
}

func TestSignalTimesAndDedup(t *testing.T) {
	env := decode[SignalEnvelope](t, `{"source":"chat","event_id":"e","modality":"text","event_time_ms":17}`)
	if env.IngestTimeMs != 17 || env.ReadyTimeMs != 17 || env.DedupKey() != "demo-user:chat:e" {
		t.Fatalf("unexpected defaults: %+v", env)
	}
	checkFields(t, env, map[string]string{"metadata": "{}", "scope": `"group-chat"`, "modality": `"text"`})
	env = decode[SignalEnvelope](t, `{"event_time_ms":17,"ingest_time_ms":0}`)
	if env.IngestTimeMs != 0 || env.ReadyTimeMs != 0 {
		t.Fatal("explicit ingest time zero must propagate to ready time")
	}
}

func TestMatterDefaultsAndProvenance(t *testing.T) {
	m := decode[MatterState](t, `{"confidence":0}`)
	if m.Confidence != 0 || m.Rev != 1 || m.Status != "active" || decode[MatterState](t, `{}`).Confidence != 1 {
		t.Fatalf("unexpected state defaults: %+v", m)
	}
	d := decode[MatterDelta](t, `{"evidence_ref":"ref#001","changed_fields":{"title":["a","b"]}}`)
	if !slices.Equal(d.EvidenceRefs, []string{"ref#001"}) || d.ChangedFields["title"] != [2]string{"a", "b"} {
		t.Fatalf("lost provenance or field order: %+v", d)
	}
	checkFields(t, d, map[string]string{"evidence_refs": `["ref#001"]`, "source_event_ids": "[]"})
}

func TestPolicyNullableFields(t *testing.T) {
	rule := decode[PolicyRule](t, `{"policy_rev":2,"expires_at_ms":0,"exceptions":[{"required_polarity":null}]}`)
	if !rule.IsActiveAt(0) || rule.IsActiveAt(1) || !(PolicyRule{}).IsActiveAt(1) {
		t.Fatal("expiry must be inclusive, nil expiry must be unbounded")
	}
	checkFields(t, rule, map[string]string{"expires_at_ms": "0", "default_action": `"digest"`})
	checkFields(t, rule.Exceptions[0], map[string]string{"required_polarity": "null", "keywords": "[]"})
	checkFields(t, PolicyException{RequiredPolarity: "success"}, map[string]string{"required_polarity": `"success"`})
}

func TestOutboxIdentity(t *testing.T) {
	e := decode[OutboxEntry](t, `{"owner":"u","matter_key":"task","matter_rev":4,"route":"notify","request_id":"q"}`)
	if e.IdempotencyKey != "default:u:task:4:notify" || e.DefaultKey("r") != "r:u:task:4:notify" {
		t.Fatalf("unexpected identity: %+v", e)
	}
	e.IdempotencyKey = "custom"
	checkFields(t, e, map[string]string{
		"request_id": `"q"`, "idempotency_key": `"custom"`, "status": `"pending"`, "delivered_ms": "null",
	})
}

func TestUsageAccounting(t *testing.T) {
	r := decode[UsageRecord](t, `{"prompt_tokens":20,"cached_tokens":7,"completion_tokens":3,
		"submitted_ms":10,"first_token_ms":16,"exec_started_ms":0,"status":"preempted"}`)
	if r.TotalTokens() != 23 || r.UncachedPromptTokens() != 13 || r.TTFTMs() != 6 {
		t.Fatalf("incorrect preemption accounting: %+v", r)
	}
	checkFields(t, r, map[string]string{"usage_source": `"server_reported"`, "exec_started_ms": "0", "slot_released_ms": "null"})
	r.CachedTokens, r.FirstTokenMs = 25, 8
	if r.UncachedPromptTokens() != 0 || r.TTFTMs() != 0 || r.TotalTokens() != 23 {
		t.Fatal("clamping must preserve all logical tokens")
	}
}
