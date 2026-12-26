package server

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"github.com/xiaoxiaoniu1/modelscope51-personal-agent/go-daemon/internal/gateway"
	"github.com/xiaoxiaoniu1/modelscope51-personal-agent/go-daemon/internal/store"
)

func testServer(t *testing.T) *Server {
	t.Helper()
	db, err := store.Open(":memory:")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { db.Close() })
	return NewServer(db, gateway.NewMockBackend("test", 100), Config{Concurrency: 2, BackendKind: "mock"})
}

func call(t *testing.T, s *Server, path, body string, code int) map[string]any {
	t.Helper()
	method := http.MethodPost
	if body == "" {
		method = http.MethodGet
	}
	w := httptest.NewRecorder()
	s.ServeHTTP(w, httptest.NewRequest(method, "/v1/"+path, strings.NewReader(body)))
	if w.Code != code || w.Header().Get("Content-Type") != "application/json" {
		t.Fatalf("%s %s got %d %s", method, path, w.Code, w.Body.String())
	}
	var out map[string]any
	if err := json.Unmarshal(w.Body.Bytes(), &out); err != nil {
		t.Fatalf("%s: %v", path, err)
	}
	return out
}

func TestRunRPCs(t *testing.T) {
	s := testServer(t)
	h := call(t, s, "health", "", 200)
	if h["engine"] != "go-daemon" || h["status"] != "ok" || h["model_id"] != "test" || h["concurrency"] != 2.0 {
		t.Fatal(h)
	}
	id := call(t, s, "runs", `{"metadata":{"trace_id":"trace","policy_mode":"matter"},"concurrency":1}`, 200)["run_id"].(string)
	base := "runs/" + id + "/"
	call(t, s, base+"gateway/config", `{"max_background_slots":1,"preempt_mode":"version_aware_resume","enable_slot_entry_freshness":true}`, 200)
	lease := call(t, s, base+"gateway/boost", `{"action":"acquire","batch_ids":["batch"]}`, 200)["lease_id"].(string)
	call(t, s, base+"gateway/boost", fmt.Sprintf(`{"action":"release","lease_id":%q}`, lease), 200)

	event := `{"event_id":"local-id","source":"inbox","modality":"text","event_time_ms":20,"evidence_ref":"private.png"}`
	for _, want := range []bool{true, false} {
		got := call(t, s, base+"events/record_if_new", event, 200)
		if got["is_new"] != want {
			t.Fatal(got)
		}
	}
	call(t, s, base+"aliases", `{"opaque_id":"ev#007","kind":"ev","raw_value":"local-id"}`, 200)
	call(t, s, base+"decisions", `{"event_id":"local-id","opaque_event_id":"ev#007","stage":"gate","decision":"pass","score":0}`, 200)
	call(t, s, base+"usage", `{"request_id":"manual","attempt":1,"prompt_tokens":10,"completion_tokens":2,"cached_tokens":7}`, 200)
	result := call(t, s, base+"generate", `{"request":{"request_id":"live","purpose":"echo","lane":"foreground","user_prompt":"local-id private.png"},"priority_rank":0}`, 200)
	u := result["usage"].(map[string]any)
	if result["text"] != "ev#007 ref#001" || u["run_id"] != id || u["usage_source"] != "mock_simulated" ||
		u["exec_started_ms"] == nil || u["slot_released_ms"] == nil {
		t.Fatal(result)
	}
	ledger := call(t, s, base+"ledger", "", 200)
	meta := ledger["runs"].([]any)[0].(map[string]any)
	if meta["run_id"] != id || meta["concurrency"] != 1.0 || meta["trace_id"] != "trace" ||
		len(ledger["event_decisions"].([]any)) != 1 || ledger["gateway_stats"] == nil {
		t.Fatal(ledger)
	}
	rows := ledger["usage_ledger"].([]any)
	if len(rows) != 2 {
		t.Fatal(rows)
	}
	var manual map[string]any
	for _, row := range rows {
		if rec := row.(map[string]any); rec["request_id"] == "manual" {
			manual = rec
		}
	}
	if manual["uncached_prompt_tokens"] != 3.0 || manual["total_tokens"] != 12.0 {
		t.Fatal(rows)
	}

	next := call(t, s, "runs", fmt.Sprintf(`{"run_id":%q}`, id), 200)["run_id"].(string)
	other := "runs/" + next + "/"
	clean := call(t, s, other+"ledger", "", 200)
	if next == id || len(clean["runs"].([]any)) != 1 || len(clean["usage_ledger"].([]any)) != 0 ||
		len(clean["event_decisions"].([]any)) != 0 || call(t, s, other+"events/record_if_new", event, 200)["is_new"] != true {
		t.Fatal(clean)
	}
}

func TestStoreProxyEndpoints(t *testing.T) {
	s := testServer(t)
	id := call(t, s, "runs", "{}", 200)["run_id"].(string)
	base := "runs/" + id + "/"
	other := "runs/" + call(t, s, "runs", "{}", 200)["run_id"].(string) + "/"
	meta := fmt.Sprintf(`{"run_id":%q,"trace_id":"test","config_json":"{\"runtime_engine\":\"go\"}"}`, id)
	call(t, s, other+"metadata", meta, 400)
	call(t, s, base+"metadata", meta, 200)
	call(t, s, base+"aliases", `{"opaque_id":"ref#001","kind":"ref","raw_value":"private"}`, 200)
	lookup := "aliases?opaque_id=ref%23001"
	if got := call(t, s, other+lookup, "", 200); got["raw_value"] != nil {
		t.Fatal(got)
	}
	call(t, s, base+"policies", `{}`, 400)
	call(t, s, base+"policies", `{"policy_rev":0,"owner":"u"}`, 200)
	call(t, s, base+"policies", `{"policy_rev":1,"owner":"u","scope":"work","expires_at_ms":10}`, 200)
	call(t, s, base+"policies", `{"policy_rev":2,"owner":"other"}`, 200)
	call(t, s, base+"matters/commit", `{"entry":{"delivery_id":"a","owner":"u","matter_key":"task","matter_rev":1,"route":"notify"}}`, 200)
	revoke := `{"matter_key":"task","latest_rev":2}`
	for _, want := range []float64{1, 0} {
		if got := call(t, s, base+"outbox/revoke_stale_pending", revoke, 200); got["revoked"] != want {
			t.Fatal(got)
		}
	}

	// Historical reads after daemon restart do not need a scheduler.
	s = NewServer(s.store, s.backend, s.cfg)
	if got := call(t, s, "runs", "", 200)["runs"].([]any); len(got) != 2 {
		t.Fatal(got)
	}
	got := call(t, s, base+"metadata", "", 200)["metadata"].(map[string]any)
	if got["trace_id"] != "test" || got["config_json"] != `{"runtime_engine":"go"}` {
		t.Fatal(got)
	}
	if got := call(t, s, base+lookup, "", 200); got["raw_value"] != "private" {
		t.Fatal(got)
	}
	for query, want := range map[string]float64{"scope=work&as_of_ms=10": 1, "scope=work&as_of_ms=11": 0, "scope=home&as_of_ms=10": 0} {
		q := call(t, s, base+"matters?owner=u&"+query, "", 200)
		if q["policy"].(map[string]any)["policy_rev"] != want {
			t.Fatal(q)
		}
	}
	out := call(t, s, base+"ledger", "", 200)["outbox"].([]any)
	if len(out) != 1 || out[0].(map[string]any)["status"] != "revoked" {
		t.Fatal(out)
	}
	call(t, s, base+"gateway/utilization", "", 404)
}

func TestOutboxAndMatters(t *testing.T) {
	s := testServer(t)
	id := call(t, s, "runs", `{"initial_policy":{"policy_rev":1,"owner":"u","default_action":"notify"},
		"initial_matters":[{"matter_key":"task","rev":1,"owner":"u","scope":"work","updated_at_ms":10}]}`, 200)["run_id"].(string)
	base := "runs/" + id + "/"
	commit := base + "matters/commit"
	a := call(t, s, commit, `{"entry":{"delivery_id":"a","owner":"u","matter_key":"task","matter_rev":1,"policy_rev":1,"route":"notify"}}`, 200)
	if a["inserted"] != true {
		t.Fatal(a)
	}
	verify := `{"delivery_id":"a","latest_matter_rev":1,"active_policy_rev":1,"allowed_route":"notify","now_ms":11}`
	for _, want := range []bool{true, false} {
		if got := call(t, s, base+"outbox/verify_and_deliver", verify, 200); got["delivered"] != want || got["reason"] != "delivered" {
			t.Fatal(got)
		}
	}
	b := `{"state":{"matter_key":"task","rev":2,"owner":"u","scope":"work","updated_at_ms":20},
		"entry":{"delivery_id":"b","owner":"u","matter_key":"task","matter_rev":2,"policy_rev":1,"route":"notify"},
		"verify_and_deliver":{"latest_matter_rev":2,"active_policy_rev":1,"allowed_route":"notify","now_ms":21}}`
	for _, want := range []bool{true, false} {
		if got := call(t, s, commit, b, 200); got["delivered"] != want || got["inserted"] != want {
			t.Fatal(got)
		}
	}
	status := call(t, s, base+"outbox/status?matter_key=task&rev=2", "", 200)
	if status["has_delivered_earlier_rev"] != true || status["has_delivered_notify"] != true {
		t.Fatal(status)
	}
	for i, when := range []int{10, 20} {
		snapshot := call(t, s, base+fmt.Sprintf("matters?owner=u&scope=work&as_of_ms=%d", when), "", 200)
		if items := snapshot["matters"].([]any); len(items) != 1 || items[0].(map[string]any)["rev"] != float64(i+1) {
			t.Fatal(snapshot)
		}
	}
	call(t, s, base+"policies", `{"policy_rev":2,"owner":"u","default_action":"digest"}`, 200)
	c := call(t, s, commit, `{"state":{"matter_key":"task","rev":3,"owner":"u","scope":"work"},
		"entry":{"delivery_id":"c","owner":"u","matter_key":"task","matter_rev":3,"policy_rev":1,"route":"notify"},
		"verify_and_deliver":true,"now_ms":31}`, 200)
	if c["delivered"] != false || c["reason"] != "stale_policy_rev" {
		t.Fatal(c)
	}
	out := call(t, s, base+"ledger", "", 200)["outbox"].([]any)
	if len(out) != 3 || out[1].(map[string]any)["delivered_ms"] != 21.0 || out[2].(map[string]any)["status"] != "revoked" {
		t.Fatal(out)
	}
	// Re-create the HTTP layer over existing storage. Validation must use
	// the persisted policy stack, and skipping cannot manufacture usage.
	s = NewServer(s.store, s.backend, s.cfg)
	call(t, s, "runs", fmt.Sprintf(`{"session_mode":"resume","run_id":%q}`, id), 200)
	result := call(t, s, base+"generate", `{"request_id":"notice","purpose":"signal_matter","bound_matter_key":"task",
		"bound_matter_rev":3,"bound_policy_rev":1,"validate_against_store":true}`, 200)
	snap := call(t, s, base+"gateway/utilization", "", 200)
	if result["recovery_action"] != "reroute" || result["discarded_or_rerouted"] != true ||
		snap["stats"].(map[string]any)["slot_entry_reroutes"] != 1.0 || snap["active_total"] != 0.0 ||
		len(call(t, s, base+"ledger", "", 200)["usage_ledger"].([]any)) != 0 {
		t.Fatal(result, snap)
	}
}

type replyingRecorder struct {
	*httptest.ResponseRecorder
	reply func([]byte)
}

func (w replyingRecorder) Flush() {
	w.ResponseRecorder.Flush()
	w.reply(w.Body.Bytes())
}

func TestInteractiveValidation(t *testing.T) {
	s := testServer(t)
	a := "runs/" + call(t, s, "runs", "{}", 200)["run_id"].(string) + "/"
	b := "runs/" + call(t, s, "runs", "{}", 200)["run_id"].(string) + "/"
	w := replyingRecorder{httptest.NewRecorder(), func(line []byte) {
		var ask map[string]any
		if err := json.Unmarshal(line, &ask); err != nil || ask["type"] != "validate" || ask["partial"] != "" {
			t.Fatalf("invalid validation frame: %s", line)
		}
		reply := fmt.Sprintf(`{"validation_id":%q,"decision":{"action":"restart","updated_user_prompt":"new","latest_matter_rev":2}}`, ask["validation_id"])
		call(t, s, b+"gateway/validate", reply, 400)
		call(t, s, a+"gateway/validate", reply, 200)
		call(t, s, a+"gateway/validate", reply, 400)
	}}
	s.ServeHTTP(w, httptest.NewRequest("POST", "/v1/"+a+"generate",
		strings.NewReader(`{"request_id":"interactive","purpose":"echo","user_prompt":"old","interactive_validation":true}`)))
	lines := strings.Split(strings.TrimSpace(w.Body.String()), "\n")
	var result map[string]any
	if len(lines) != 2 || json.Unmarshal([]byte(lines[1]), &result) != nil || result["type"] != "result" ||
		result["result"].(map[string]any)["text"] != "new" || result["result"].(map[string]any)["bound_matter_rev"] != 2.0 {
		t.Fatal(lines)
	}
}

func TestInteractiveValidationCannotReviveCancelledMatter(t *testing.T) {
	s := testServer(t)
	id := call(t, s, "runs", `{"initial_matters":[{"matter_key":"task","rev":2,"status":"cancelled"}]}`, 200)["run_id"].(string)
	base := "runs/" + id + "/"
	w := replyingRecorder{httptest.NewRecorder(), func(line []byte) {
		var frame struct {
			ID string `json:"validation_id"`
		}
		if err := json.Unmarshal(line, &frame); err != nil {
			t.Fatal(err)
		}
		call(t, s, base+"gateway/validate", fmt.Sprintf(`{"validation_id":%q,"decision":{"action":"resume"}}`, frame.ID), 200)
	}}
	s.ServeHTTP(w, httptest.NewRequest("POST", "/v1/"+base+"generate", strings.NewReader(
		`{"request_id":"queued","bound_matter_key":"task","bound_matter_rev":1,
		"interactive_validation":true,"validate_against_store":true}`)))
	if !strings.Contains(w.Body.String(), `"type":"validate"`) || !strings.Contains(w.Body.String(), `"status":"skipped_before_exec"`) {
		t.Fatal(w.Body.String())
	}
	ledger := call(t, s, base+"ledger", "", 200)
	if len(ledger["usage_ledger"].([]any)) != 0 || ledger["gateway_stats"].(map[string]any)["slot_entry_discards"] != 1.0 {
		t.Fatal(ledger)
	}
}

func TestConcurrentPublication(t *testing.T) {
	s := testServer(t)
	base := "runs/" + call(t, s, "runs", `{"initial_policy":{"owner":"u","policy_rev":1,"default_action":"notify"}}`, 200)["run_id"].(string)
	var wg sync.WaitGroup
	for i := range 8 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			body := fmt.Sprintf(`{"entry":{"delivery_id":"d%d","idempotency_key":"k%d","owner":"u","matter_key":"task","matter_rev":1,"policy_rev":1,"route":"notify"},"verify_and_deliver":true}`, i, i)
			w := httptest.NewRecorder()
			s.ServeHTTP(w, httptest.NewRequest("POST", "/v1/"+base+"/matters/commit", strings.NewReader(body)))
			if w.Code != http.StatusOK {
				t.Errorf("concurrent commit: %d %s", w.Code, w.Body.String())
			}
		}()
	}
	wg.Wait()
	out := call(t, s, base+"/ledger", "", 200)["outbox"].([]any)
	if len(out) != 1 || out[0].(map[string]any)["status"] != "delivered" {
		t.Fatal(out)
	}
}

func TestBadRequests(t *testing.T) {
	s := testServer(t)
	for _, invalid := range []string{`null`, `{}{}`, `{"session_mode":"resume"}`, `{"concurrency":0}`, `{"preempt_mode":"bad"}`} {
		call(t, s, "runs", invalid, 400)
	}
	call(t, s, "runs/unknown/ledger", "", 404)
	base := "runs/" + call(t, s, "runs", "{}", 200)["run_id"].(string) + "/"
	call(t, s, base+"generate", "{}", 400)
	call(t, s, base+"gateway/config", `{"max_background_slots":3}`, 400)
	call(t, s, base+"gateway/boost", `{"action":"release"}`, 400)
	call(t, s, base+"matters/commit", `{"state":{"matter_key":"task"},"verify_and_deliver":true}`, 400)
	call(t, s, base+"outbox/status", "", 400)
	call(t, s, base+"matters?as_of_ms=text", "", 400)
}
