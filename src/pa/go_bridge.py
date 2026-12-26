"""Local transport and run-scoped proxies for the Go daemon."""

from __future__ import annotations

import asyncio
import http.client
import json
import select
import socket
import subprocess
from collections.abc import Callable
from contextlib import closing, contextmanager
from dataclasses import asdict, replace
from pathlib import Path
from urllib.parse import quote, unquote, urlencode, urlsplit
from uuid import uuid4
from weakref import WeakKeyDictionary

from pa.model import GatewayPreemptionStats, GenerationRequest, GenerationResult
from pa.schema import (
    ActionRoute, BackendCapabilities, MatterDelta, MatterState, OutboxEntry, PolicyRule,
    RecoveryAction, RunMetadata, SignalEnvelope, UsageRecord,
)
from pa.store import SQLiteStore


def ensure_go_daemon_binary(rebuild: bool = False) -> Path:
    root = Path(__file__).resolve().parents[2] / "go-daemon"
    binary = root / "bin" / "pa-daemon"
    if not (root / "go.mod").is_file():
        raise FileNotFoundError(f"Missing Go daemon sources in {root}. Supply --go-daemon-url to attach.")
    if not rebuild and binary.is_file():
        built = binary.stat().st_mtime_ns
        if all(p.stat().st_mtime_ns <= built for p in [root / "go.mod", *root.rglob("*.go")]):
            return binary
    binary.parent.mkdir(exist_ok=True)
    subprocess.run(["go", "build", "-o", "bin/pa-daemon", "./cmd/pa-daemon"], cwd=root, check=True)
    return binary


def daemon_command(*, db_path, backend, upstream_url, backend_profile, model, api_key, speedup,
                   concurrency, addr, unix_socket) -> list[str]:
    args = [str(ensure_go_daemon_binary()), "--db-path", str(Path(db_path).expanduser()),
            "--backend", backend, "--upstream-url", upstream_url, "--backend-profile", backend_profile,
            "--model", model, "--api-key", api_key, "--speedup", str(speedup),
            "--concurrency", str(concurrency), "--addr", addr]
    if unix_socket:
        args.extend(["--unix-socket", str(unix_socket)])
    return args


class _UnixConnection(http.client.HTTPConnection):
    def __init__(self, path: str, timeout: float):
        super().__init__("localhost", timeout=timeout)
        self.path = path

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.path)


class GoDaemonClient:
    """One direct connection per RPC, including nested calls from a slot validator."""

    def __init__(self, url: str, timeout: float = 300.0):
        self.url = url
        self.timeout = timeout
        target = urlsplit(url)
        if target.query or target.fragment or target.username is not None:
            raise ValueError("Expected a local daemon URL without credentials, query or fragment")
        if target.scheme == "unix" and not target.netloc and target.path.startswith("/"):
            self._socket = unquote(target.path)
        elif (target.scheme == "http" and target.hostname in ("127.0.0.1", "localhost", "::1")
              and target.port and target.path in ("", "/")):
            self._socket = None
            self._host, self._port = target.hostname, target.port
        else:
            raise ValueError("Expected unix:///path/to/socket or http://127.0.0.1:port")

    def _connection(self):
        if self._socket:
            return _UnixConnection(self._socket, self.timeout)
        return http.client.HTTPConnection(self._host, self._port, timeout=self.timeout)

    def request(self, method: str, path: str, payload: dict | None = None, *, on_validate=None) -> dict:
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode() if payload is not None else None
        with closing(self._connection()) as conn:
            conn.request(method, path, body, {"Content-Type": "application/json"})
            with conn.getresponse() as response:
                if response.status != 200:
                    detail = response.read().decode(errors="replace")
                    raise RuntimeError(f"{method} {path} returned HTTP {response.status}: {detail}")
                if on_validate is None:
                    return json.load(response)
                for line in response:
                    frame = json.loads(line)
                    if frame["type"] == "result":
                        return frame["result"]
                    if frame["type"] != "validate":
                        raise RuntimeError(frame.get("error", "Invalid generation frame"))
                    decision = on_validate(frame)
                    self.request("POST", path.removesuffix("/generate") + "/gateway/validate",
                                 {"validation_id": frame["validation_id"], "decision": decision})
                raise RuntimeError("Go daemon closed the generation stream without a result")


class GoDaemonProcess:
    """Own a short-lived local daemon, or attach without taking ownership."""

    def __init__(self, db_path: str | Path = ":memory:", *, backend: str = "mock",
                 upstream_url: str = "http://127.0.0.1:8000/v1", backend_profile: str = "vllm",
                 model: str | None = None, api_key: str = "EMPTY", speedup: float = 10.0,
                 concurrency: int = 1, unix_socket: bool = True, addr: str = "127.0.0.1:0",
                 daemon_url: str | None = None, timeout: float = 10.0):
        self.url = daemon_url
        self.timeout = timeout
        self.process = None
        self.socket_path = Path(f"/tmp/pa-{uuid4().hex}.sock") if unix_socket and not daemon_url else None
        self._options = dict(db_path=db_path, backend=backend, upstream_url=upstream_url,
                             backend_profile=backend_profile, api_key=api_key, speedup=speedup,
                             model=model or ("mock-qwen3-4b-q4" if backend == "mock" else "qwen3-4b"),
                             concurrency=concurrency, addr=addr, unix_socket=self.socket_path)

    def start(self) -> GoDaemonProcess:
        try:
            if not self.url:
                proc = self.process = subprocess.Popen(daemon_command(**self._options), stdout=subprocess.PIPE,
                                                       stderr=subprocess.STDOUT, text=True)
                if not select.select([proc.stdout], [], [], self.timeout)[0]:
                    raise TimeoutError(f"pa-daemon did not report PA_DAEMON_READY within {self.timeout}s")
                line = proc.stdout.readline().strip()
                if not line.startswith("PA_DAEMON_READY "):
                    raise RuntimeError(f"pa-daemon failed to start: {line or 'unexpected EOF'}")
                self.url = ("unix://" if self.socket_path else "http://") + line.split(maxsplit=1)[1]
            try:
                self.health = GoDaemonClient(self.url, self.timeout).request("GET", "/v1/health")
            except TimeoutError as exc:
                raise TimeoutError(f"GET {self.url}/v1/health timed out after {self.timeout}s") from exc
            if self.health.get("status") != "ok" or self.health.get("engine") != "go-daemon":
                raise RuntimeError(f"Unexpected daemon health response at {self.url}")
            self.client = GoDaemonClient(self.url)
            return self
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        proc = self.process
        if proc is None:
            return
        self.process = self.url = None
        try:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        finally:
            proc.stdout.close()
            if self.socket_path:
                self.socket_path.unlink(missing_ok=True)

    def __enter__(self) -> GoDaemonProcess:
        return self.start()

    def __exit__(self, *exc) -> None:
        self.close()


def _run_path(run_id: str) -> str:
    if not run_id or run_id in (".", "..") or "/" in run_id:
        raise ValueError("invalid run_id")
    return "/v1/runs/" + quote(run_id, safe="")


class GoSQLiteStoreProxy:
    """The daemon owns the connection and serializes each transaction."""

    def __init__(self, client: GoDaemonClient, run_id: str) -> None:
        self.client = client
        self.run_id = run_id
        self._path = _run_path(run_id)

    def _post(self, path: str, payload: dict) -> dict:
        return self.client.request("POST", self._path + path, payload)

    def save_run_metadata(self, metadata: RunMetadata) -> None:
        if metadata.run_id != self.run_id:
            raise ValueError("metadata run_id does not match the current run")
        self._post("/metadata", asdict(metadata))

    def get_run_metadata(self, run_id: str | None = None) -> RunMetadata | None:
        path = _run_path(run_id or self.run_id)
        row = self.client.request("GET", path + "/metadata")["metadata"]
        return RunMetadata(**row) if row else None

    def list_all_runs(self) -> list[dict]:
        return self.client.request("GET", "/v1/runs")["runs"]

    def record_event_if_new(self, env: SignalEnvelope) -> bool:
        return self._post("/events/record_if_new", env.to_dict())["is_new"]

    def save_matter_revision(self, state: MatterState) -> None:
        self.commit_matter_and_outbox(state, None, revoke_older_pending=False)

    def save_policy(self, rule: PolicyRule) -> None:
        self._post("/policies", asdict(rule))

    def enqueue_outbox(self, entry: OutboxEntry) -> None:
        self.commit_matter_and_outbox(None, entry)

    def commit_matter_and_outbox(
        self, state: MatterState | None, entry: OutboxEntry | None, revoke_older_pending: bool = True,
    ) -> tuple[bool, int]:
        if state is None and entry is None:
            return False, 0
        result = self._post("/matters/commit", {
            "state": asdict(state) if state else None, "entry": asdict(entry) if entry else None,
            "revoke_older_pending": revoke_older_pending,
        })
        return result["inserted"], result["revoked"]

    def revoke_stale_pending(self, matter_key: str, latest_rev: int) -> int:
        return self._post("/outbox/revoke_stale_pending", {
            "matter_key": matter_key, "latest_rev": latest_rev,
        })["revoked"]

    def _status(self, matter_key: str, rev: int) -> dict:
        query = urlencode({"matter_key": matter_key, "matter_rev": rev})
        return self.client.request("GET", self._path + "/outbox/status?" + query)

    def has_delivered_earlier_rev(self, matter_key: str, latest_rev: int) -> bool:
        return self._status(matter_key, latest_rev)["has_delivered_earlier_rev"]

    def has_delivered_notify(self, matter_key: str, rev: int) -> bool:
        return self._status(matter_key, rev)["has_delivered_notify"]

    def verify_and_deliver(
        self, delivery_id: str, latest_matter_rev: int, active_policy_rev: int,
        allowed_route: ActionRoute, now_ms: int,
    ) -> tuple[bool, str]:
        result = self._post("/outbox/verify_and_deliver", {
            "delivery_id": delivery_id, "latest_matter_rev": latest_matter_rev,
            "active_policy_rev": active_policy_rev, "allowed_route": allowed_route, "now_ms": now_ms,
        })
        return result["delivered"], result["reason"]

    # This pure snapshot filter must preserve delta identity for the digest scheduler.
    filter_valid_digest_deltas = SQLiteStore.filter_valid_digest_deltas

    def record_usage(self, rec: UsageRecord) -> None:
        self._post("/usage", {**asdict(rec), "run_id": self.run_id})

    def _ledger(self, run_id: str | None) -> dict:
        return self.client.request("GET", _run_path(run_id or self.run_id) + "/ledger")

    def list_outbox(self, run_id: str | None = None) -> list[dict]:
        return self._ledger(run_id)["outbox"]

    def list_usage(self, run_id: str | None = None) -> list[UsageRecord]:
        # The wire format includes computed fields such as total_tokens.
        return [UsageRecord(**{k: v for k, v in row.items() if k in UsageRecord.__dataclass_fields__})
                for row in self._ledger(run_id)["usage_ledger"]]

    def record_decision(
        self, event_id: str, stage: str, decision: str, reason: str = "", at_ms: int = 0,
        opaque_event_id: str = "", score: float | None = None, tau_drop: float | None = None,
        tau_defer: float | None = None, matter_key: str = "", matter_rev: int | None = None,
        policy_rev: int | None = None,
    ) -> None:
        self._post("/decisions", {
            "event_id": event_id, "stage": stage, "decision": decision, "reason": reason,
            "at_ms": at_ms, "opaque_event_id": opaque_event_id, "score": score,
            "tau_drop": tau_drop, "tau_defer": tau_defer, "matter_key": matter_key,
            "matter_rev": matter_rev, "policy_rev": policy_rev,
        })

    def list_decisions(self, run_id: str | None = None) -> list[dict]:
        return self._ledger(run_id)["event_decisions"]

    def record_opaque_mapping(self, opaque_id: str, kind: str, raw_value: str) -> None:
        self._post("/aliases", {"opaque_id": opaque_id, "kind": kind, "raw_value": raw_value})

    def resolve_opaque_mapping(self, opaque_id: str) -> str | None:
        query = urlencode({"opaque_id": opaque_id})
        return self.client.request("GET", self._path + "/aliases?" + query)["raw_value"]

    def query_memory_as_of(
        self, owner: str, scope: str, as_of_ms: int,
    ) -> tuple[list[MatterState], dict | None]:
        query = urlencode({"owner": owner, "scope": scope, "as_of_ms": as_of_ms})
        data = self.client.request("GET", self._path + "/matters?" + query)
        return [MatterState(**row) for row in data["matters"]], data.get("policy")

    def query_matters_as_of(self, owner: str, scope: str, as_of_ms: int) -> list[MatterState]:
        return self.query_memory_as_of(owner, scope, as_of_ms)[0]

    def close(self) -> None:
        """The client and daemon can still serve other runs."""


class GoPriorityGatewayProxy:
    """Go owns admission and accounting. Runtime validators stay on the asyncio loop."""

    def __init__(self, client: GoDaemonClient, run_id: str, concurrency: int = 1,
                 reserve_foreground_slot: bool = True, preempt_mode: str = "version_aware_resume",
                 max_bg_wait_ms: int = 10_000, enable_slot_entry_freshness: bool = True,
                 max_background_slots: int | None = None):
        self.client = client
        self.run_id = run_id
        self._path = _run_path(run_id)
        self.concurrency = concurrency
        self.preempt_mode = preempt_mode
        self.enable_slot_entry_freshness = enable_slot_entry_freshness
        if max_background_slots is None:
            max_background_slots = max(1, concurrency - int(reserve_foreground_slot))
        self.max_background_slots = max_background_slots
        self.max_bg_wait_ms = max_bg_wait_ms
        self._batches = WeakKeyDictionary()
        self.stats = GatewayPreemptionStats()
        self._config = None
        self._sync_config()

    def _sync_config(self):
        # PersonalAgentRuntime applies baseline and ablation overrides after construction.
        config = dict(preempt_mode=self.preempt_mode, max_background_slots=self.max_background_slots,
                      max_bg_wait_ms=self.max_bg_wait_ms,
                      enable_slot_entry_freshness=self.enable_slot_entry_freshness
                      and self.preempt_mode == "version_aware_resume")
        if config != self._config:
            reply = self.client.request("POST", self._path + "/gateway/config", config)
            self.capabilities = BackendCapabilities(**reply["capabilities"])
            self._config = config

    def _snapshot(self) -> dict:
        data = self.client.request("GET", self._path + "/gateway/utilization")
        self.stats = GatewayPreemptionStats(**data["stats"])
        return data

    def current_utilization(self) -> float:
        return self._snapshot()["utilization"]

    def queue_state(self) -> tuple[int, int]:
        data = self._snapshot()
        return data["queued_total"], data["active_total"]

    def _batch_id(self, task: asyncio.Task) -> str:
        # A dependency may be boosted before the first slice enters execute().
        if task not in self._batches:
            self._batches[task] = uuid4().hex
        return self._batches[task]

    @contextmanager
    def inherit_priority(self, tasks: list[asyncio.Task]):
        if not tasks:
            yield
            return
        path = self._path + "/gateway/boost"
        ids = [self._batch_id(task) for task in tasks]
        lease = self.client.request("POST", path, {"action": "acquire", "batch_ids": ids})
        try:
            yield
        finally:
            self.client.request("POST", path, {"action": "release", "lease_id": lease["lease_id"]})

    async def execute(
        self, req: GenerationRequest, priority_rank: int = 1, deadline_ms: int | None = None,
        slack_ms: int = 0, respect_priority: bool = True, on_usage: Callable[[UsageRecord], None] | None = None,
        *, delta: MatterDelta | None = None, digest_items: list[MatterDelta] | None = None,
    ) -> GenerationResult:
        self._sync_config()
        validator = req.recovery_validator
        payload = {k: getattr(req, k) for k in GenerationRequest.__dataclass_fields__ if k != "recovery_validator"}
        if deadline_ms is not None:
            payload["deadline_ms"] = deadline_ms
        if delta is None:
            delta = getattr(validator, "delta", None)
        if digest_items is None:
            digest_items = getattr(validator, "digest_items", None)
        if delta is not None:
            payload["delta"] = asdict(delta)
        if digest_items is not None:
            payload["digest_items"] = [asdict(d) for d in digest_items]
        payload.update(batch_id=self._batch_id(asyncio.current_task()), priority_rank=priority_rank,
                       slack_ms=slack_ms, respect_priority=respect_priority,
                       validate_against_store=bool(req.bound_matter_key) and (
                           validator is None or delta is not None or digest_items is not None))
        options = {}
        if validator is not None and self.preempt_mode == "version_aware_resume":
            loop = asyncio.get_running_loop()

            async def validate(frame):
                current = replace(req, **{k: v for k, v in frame["request"].items()
                                          if k in payload and k in GenerationRequest.__dataclass_fields__})
                return asdict(validator(current, frame["partial"], frame["now_ms"]))

            def on_validate(frame):
                return asyncio.run_coroutine_threadsafe(validate(frame), loop).result()

            options["on_validate"] = on_validate
            payload["interactive_validation"] = True

        raw = await asyncio.to_thread(self.client.request, "POST", self._path + "/generate", payload, **options)
        self._snapshot()
        usage = UsageRecord(**raw["usage"])
        if on_usage is not None and usage.status != "skipped_before_exec":
            # A rejected retry returns the previous attempt, never an additional call.
            for attempt in raw.get("attempts", [])[:-1]:
                on_usage(UsageRecord(**attempt))
            on_usage(usage)
        result = {k: v for k, v in raw.items() if k in GenerationResult.__dataclass_fields__}
        result.update(usage=usage, recovery_action=RecoveryAction(raw["recovery_action"]))
        return GenerationResult(**result)
