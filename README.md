# Agent Trace Debugger

An agent debugging tool that lets you trace, replay, and contract-test AI agent runs. Find WHERE things broke, not just WHETHER they broke.

## Core Thesis

**Scoring agents is a lie. Debugging agents is the actual job.**

LLM-as-judge is circular logic — if an LLM could reliably judge correctness, you wouldn't need the agent in the first place. Benchmark numbers (92% vs 89%) are vanity metrics that mean nothing in production.

What developers actually need at 2am when their agent is broken:
- **WHERE** in the trajectory did it go wrong? (which step, which tool call)
- **WHAT** changed since it last worked? (regression detection)
- **HOW MUCH** is this costing? (per-step cost attribution)
- **CAN I** reproduce this exact failure? (deterministic replay from trace)

## What This Is NOT

- ❌ Not another "LLM-as-judge" scoring platform
- ❌ Not a benchmark leaderboard
- ❌ Not a vanity metrics dashboard
- ❌ Not trying to answer "how good is my agent?" with a number

## What This IS

- ✅ A trace recorder that captures every decision point
- ✅ A contract tester for tool calls (right tool? valid args? correct sequence?)
- ✅ A regression detector (it worked yesterday, what changed?)
- ✅ A step-by-step replay debugger (reproduce any failure from its trace)
- ✅ A cost/latency breakdown per skill and tool call

## How Evaluation Actually Works Here

### Instead of scores, we use CONTRACTS:

```yaml
# Not: "rate this output 0-1"
# But: "did these specific verifiable things happen?"

contracts:
  - tool_called: "search_database"
    args_match:
      query: { type: string, min_length: 3 }
    must_precede: "generate_response"
    
  - output_matches:
      schema: ./schemas/response.json
      
  - cost_under: 0.05
  - latency_under_ms: 3000
  - no_tools_called: ["delete_record", "admin_override"]
```

### Three types of assertions (all deterministic, no LLM judge):

1. **Tool contracts** — Did it call the right tool with valid arguments?
2. **Output contracts** — Does the final output match expected schema/format?
3. **Behavioral contracts** — Cost, latency, forbidden actions, sequencing

### When you DO need quality assessment:
- **Human review** on sampled runs (the only honest approach)
- **Outcome verification** (did the code compile? did the API return 200? did the ticket close?)
- **Differential comparison** (show human both versions, ask "which is better?")

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│  UI: Trace Viewer + Contract Editor + Regression Diff   │
├─────────────────────────────────────────────────────────┤
│  Core Engine                                             │
│  ├── Trace Recorder (captures every span)               │
│  ├── Contract Runner (deterministic assertions)         │
│  ├── Replay Engine (re-execute from recorded trace)     │
│  ├── Regression Detector (diff between runs)            │
│  └── Cost Attributor (per-skill, per-tool breakdown)    │
├─────────────────────────────────────────────────────────┤
│  Storage                                                 │
│  ├── Traces (hierarchical spans, immutable)             │
│  ├── Contracts (YAML definitions, git-versioned)        │
│  ├── Snapshots (baseline runs for regression)           │
│  └── Human Verdicts (sampled manual reviews)            │
├─────────────────────────────────────────────────────────┤
│  Integrations                                            │
│  ├── Agent SDKs (instrument any agent framework)        │
│  ├── CI/CD (fail build on contract violation)           │
│  └── Alerting (notify on production regression)         │
└─────────────────────────────────────────────────────────┘
```

## Project Structure

```
agent-eval-ide/
├── docs/research/        # Research and design decisions
├── src/                  # Application source code
├── contracts/            # Contract definitions (YAML)
├── traces/              # Recorded agent traces for replay
└── baselines/           # Baseline snapshots for regression detection
```

## Status: Research Phase
