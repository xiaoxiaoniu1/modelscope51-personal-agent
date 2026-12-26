package types

import (
	"cmp"
	"encoding/json"
)

// Python dataclass list defaults are [] on the wire, including for Go literals.
func list[T any](v []T) []T {
	if v == nil {
		return []T{}
	}
	return v
}

func (p PolicyRule) WithDefaults() PolicyRule {
	p.Owner = cmp.Or(p.Owner, "demo-user")
	p.Scope = cmp.Or(p.Scope, "*")
	p.DefaultAction = cmp.Or(p.DefaultAction, RouteDigest)
	p.RawInstruction = cmp.Or(p.RawInstruction, "default")
	p.Exceptions = list(p.Exceptions)
	p.FocusKeywords = list(p.FocusKeywords)
	p.ExcludedKeywords = list(p.ExcludedKeywords)
	return p
}

func (p PolicyRule) MarshalJSON() ([]byte, error) {
	type wire PolicyRule
	return json.Marshal(wire(p.WithDefaults()))
}

func (p *PolicyRule) UnmarshalJSON(b []byte) error {
	type wire PolicyRule
	*p = PolicyRule{}.WithDefaults()
	return json.Unmarshal(b, (*wire)(p))
}

func (e PolicyException) MarshalJSON() ([]byte, error) {
	type wire PolicyException
	e.Keywords = list(e.Keywords)
	e.RequiredStatusCues = list(e.RequiredStatusCues)
	e.ExcludedStatusCues = list(e.ExcludedStatusCues)
	e.ExcludeKeywords = list(e.ExcludeKeywords)
	var polarity *string
	if e.RequiredPolarity != "" {
		polarity = &e.RequiredPolarity
	}
	return json.Marshal(struct {
		wire
		Polarity *string `json:"required_polarity"`
	}{wire(e), polarity})
}

func (c *BackendCapabilities) UnmarshalJSON(b []byte) error {
	type wire BackendCapabilities
	*c = BackendCapabilities{SupportsStreamAbort: true}
	return json.Unmarshal(b, (*wire)(c))
}

func (s SignalEnvelope) WithDefaults() SignalEnvelope {
	s.Owner = cmp.Or(s.Owner, "demo-user")
	s.Scope = cmp.Or(s.Scope, "group-chat")
	if s.Metadata == nil {
		s.Metadata = map[string]any{}
	}
	return s
}

func (s SignalEnvelope) MarshalJSON() ([]byte, error) {
	type wire SignalEnvelope
	return json.Marshal(wire(s.WithDefaults()))
}

func (s *SignalEnvelope) UnmarshalJSON(b []byte) error {
	// Distinguish missing timestamps from an explicit time of zero.
	type wire SignalEnvelope
	var raw struct {
		wire
		Ingest *int64 `json:"ingest_time_ms"`
		Ready  *int64 `json:"ready_time_ms"`
	}
	if err := json.Unmarshal(b, &raw); err != nil {
		return err
	}
	*s = SignalEnvelope(raw.wire).WithDefaults()
	s.IngestTimeMs = s.EventTimeMs
	if raw.Ingest != nil {
		s.IngestTimeMs = *raw.Ingest
	}
	s.ReadyTimeMs = s.IngestTimeMs
	if raw.Ready != nil {
		s.ReadyTimeMs = *raw.Ready
	}
	return nil
}

func (s *MatterState) UnmarshalJSON(b []byte) error {
	type wire MatterState
	*s = MatterState{Rev: 1, Status: "active", Confidence: 1}
	return json.Unmarshal(b, (*wire)(s))
}

func (s MatterState) MarshalJSON() ([]byte, error) {
	type wire MatterState
	s.EvidenceRefs = list(s.EvidenceRefs)
	s.HistoryTimes = list(s.HistoryTimes)
	s.HistoryLocations = list(s.HistoryLocations)
	s.EntityTags = list(s.EntityTags)
	return json.Marshal(wire(s))
}

func (d MatterDelta) withDefaults() MatterDelta {
	if len(d.EvidenceRefs) == 0 && d.EvidenceRef != "" {
		d.EvidenceRefs = []string{d.EvidenceRef}
	}
	d.SourceEventIDs = list(d.SourceEventIDs)
	d.EvidenceRefs = list(d.EvidenceRefs)
	if d.ChangedFields == nil {
		d.ChangedFields = map[string][2]string{}
	}
	return d
}

func (d MatterDelta) MarshalJSON() ([]byte, error) {
	type wire MatterDelta
	return json.Marshal(wire(d.withDefaults()))
}

func (d *MatterDelta) UnmarshalJSON(b []byte) error {
	type wire MatterDelta
	var v wire
	if err := json.Unmarshal(b, &v); err != nil {
		return err
	}
	*d = MatterDelta(v).withDefaults()
	return nil
}

func (e OutboxEntry) WithDefaults() OutboxEntry {
	e.Status = cmp.Or(e.Status, "pending")
	e.RunID = cmp.Or(e.RunID, "default")
	if e.IdempotencyKey == "" {
		e.IdempotencyKey = e.DefaultKey(e.RunID)
	}
	e.EvidenceRefs = list(e.EvidenceRefs)
	return e
}

func (e OutboxEntry) MarshalJSON() ([]byte, error) {
	type wire OutboxEntry
	return json.Marshal(wire(e.WithDefaults()))
}

func (e *OutboxEntry) UnmarshalJSON(b []byte) error {
	type wire OutboxEntry
	var v wire
	if err := json.Unmarshal(b, &v); err != nil {
		return err
	}
	*e = OutboxEntry(v).WithDefaults()
	return nil
}

func (r UsageRecord) WithDefaults() UsageRecord {
	r.Status = cmp.Or(r.Status, "ok")
	r.RunID = cmp.Or(r.RunID, "default")
	r.UsageSource = cmp.Or(r.UsageSource, "server_reported")
	r.RecoveryAction = cmp.Or(r.RecoveryAction, RecoveryNone)
	return r
}

func (r UsageRecord) MarshalJSON() ([]byte, error) {
	type wire UsageRecord
	return json.Marshal(wire(r.WithDefaults()))
}

func (r *UsageRecord) UnmarshalJSON(b []byte) error {
	type wire UsageRecord
	*r = UsageRecord{}.WithDefaults()
	return json.Unmarshal(b, (*wire)(r))
}

func (m RunMetadata) MarshalJSON() ([]byte, error) {
	type wire RunMetadata
	m.ConfigJSON = cmp.Or(m.ConfigJSON, "{}")
	return json.Marshal(wire(m))
}

func (m *RunMetadata) UnmarshalJSON(b []byte) error {
	type wire RunMetadata
	*m = RunMetadata{ConfigJSON: "{}"}
	return json.Unmarshal(b, (*wire)(m))
}
