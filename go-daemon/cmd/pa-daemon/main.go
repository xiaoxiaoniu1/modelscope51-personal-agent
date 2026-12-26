package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"log"
	"net"
	"net/http"
	"os"
	"os/signal"
	"syscall"
	"time"

	"github.com/xiaoxiaoniu1/modelscope51-personal-agent/go-daemon/internal/gateway"
	"github.com/xiaoxiaoniu1/modelscope51-personal-agent/go-daemon/internal/server"
	"github.com/xiaoxiaoniu1/modelscope51-personal-agent/go-daemon/internal/store"
)

func main() {
	if err := run(); err != nil {
		log.Fatal(err)
	}
}

func run() error {
	addr := flag.String("addr", "127.0.0.1:8090", "HTTP listen address")
	socket := flag.String("unix-socket", "", "listen on a Unix socket instead of TCP")
	dbPath := flag.String("db-path", ":memory:", "SQLite database")
	kind := flag.String("backend", "mock", "mock or openai")
	upstream := flag.String("upstream-url", "http://127.0.0.1:8000/v1", "OpenAI-compatible API base URL")
	profile := flag.String("backend-profile", "vllm", "vllm, polystrata, llamacpp, or generic_openai")
	model := flag.String("model", "Qwen/Qwen3.5-9B", "inference model ID")
	apiKey := flag.String("api-key", "EMPTY", "upstream API key")
	speedup := flag.Float64("speedup", 10, "mock clock speed multiplier")
	concurrency := flag.Int("concurrency", 1, "default inference slots per run")
	flag.Parse()
	if *concurrency < 1 {
		return errors.New("concurrency must be positive")
	}
	var backend gateway.Backend
	switch *kind {
	case "mock":
		backend = gateway.NewMockBackend(*model, *speedup)
	case "openai":
		b, err := gateway.NewOpenAIBackend(*upstream, *model, *apiKey, *profile)
		if err != nil {
			return err
		}
		backend = b
	default:
		return fmt.Errorf("unknown backend %q", *kind)
	}

	db, err := store.Open(*dbPath)
	if err != nil {
		return err
	}
	defer db.Close()
	handler := server.NewServer(db, backend, server.Config{Concurrency: *concurrency, ModelID: *model, BackendKind: *kind})
	srv := &http.Server{Handler: handler, ReadHeaderTimeout: 5 * time.Second}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	network, target := "tcp", *addr
	if *socket != "" {
		network, target = "unix", *socket
	}
	listener, err := net.Listen(network, target)
	if err != nil {
		return err
	}
	defer listener.Close()
	// os.Stdout is an unbuffered file. Report the actual port for :0.
	if _, err := fmt.Fprintln(os.Stdout, "PA_DAEMON_READY", listener.Addr()); err != nil {
		return err
	}
	done := make(chan error, 1)
	go func() { done <- srv.Serve(listener) }()
	select {
	case err := <-done:
		return err
	case <-ctx.Done():
		shutdown, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		if err := srv.Shutdown(shutdown); err != nil {
			_ = srv.Close()
			return err
		}
		return nil
	}
}
