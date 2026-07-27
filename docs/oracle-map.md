# Oracle Map: voice-engine-swift

Maps each subsystem to the relevant orbit oracle lens and source document.
The lens tells you WHICH oracle to consult. The oracle tells you the invariant.

---

## How to use this

1. Working on a subsystem? Look up which lens applies.
2. Read the lens section in `framework.md` to understand the problem type.
3. Read the referenced oracle document for canonical invariants.
4. Check `docs/invariants.md` for the corresponding tensor equation.
5. Write a test or runtime assertion that proves the invariant holds.

---

## Subsystem → Lens → Oracle Mapping

| Subsystem | Lens | Oracle | Source Section |
|---|---|---|---|
| **AudioCapture** | Lens 3 (Platform Contracts) | `apple-platform-oracle.md` | §3.3 Background Tasks — Time Budget; §4.2 Entitlements (microphone) |
| **MoonshineEngine** | Lens 5 (Data Quality) | `apple-platform-oracle.md` | §2.2 Concurrency — async/await/actors; §2.1 Memory — ARC; §1.4 Instruments |
| **MoonshineEngine** | Lens 3 (Platform Contracts) | `apple-platform-oracle.md` | §1.5 Swift Package Manager — dependency model |
| **AppController** | Lens 1 (Relationship Arrows — Liveness) | `ostep-oracle.md` | §1 CPU Virtualization — timeouts, preemption, context cancellation |
| **AppController** | Lens 1 (Relationship Arrows — Ownership) | `ostep-oracle.md` | §2 Memory Virtualization — isolation, ARC |
| **AppController** | Lens 3 (Platform Contracts) | `apple-platform-oracle.md` | §2.2 Concurrency — @MainActor, Task cancellation, weak self |
| **AppController** | Lens 3 (Platform Contracts) | `apple-platform-oracle.md` | §3.2 UIKit/AppKit — imperative UI, main thread requirement |
| **AppController** | Lens 3 (Platform Contracts) | `apple-platform-oracle.md` | §4.3 Launch Constraints — daemon lifecycle, launchd |
| **CLI / Daemon entry** | Lens 1 (Relationship Arrows — Liveness) | `ostep-oracle.md` | §1 CPU Virtualization — signal handling, graceful shutdown |
| **Paster** | Lens 1 (Relationship Arrows — Non-Interference) | `apple-platform-oracle.md` | §2.5 Property Wrappers; §3.2 UIKit/AppKit |
| **PunctuationService** | Lens 5 (Data Quality) | — | §6.2: schema, distribution, completeness of ML output |
| **VAD** | Lens 5 (Data Quality) | — | §7: threshold-based classification, boundary conditions |
| **CapitalizationService** | Lens 2 (Deep Modules) | `ousterhout-oracle.md` | §6.3: deep module — idempotent, stateless, minimal interface |
| **VocabularyService** | Lens 2 (Deep Modules) | `ousterhout-oracle.md` | Small interface, information hiding behind UserDefaults |
| **ParakeetEngine** | Lens 1 (Relationship Arrows — Liveness) | `ostep-oracle.md` | §1 CPU Virtualization — process lifecycle, timeout, IPC |
| **ParakeetEngine** | Lens 6 (Trust Boundaries) | `saltzer-schroeder-oracle.md` | IPC boundary between Swift and Python process |
| **SettingsWindow** | Lens 3 (Platform Contracts) | `apple-platform-oracle.md` | §3.1 SwiftUI — declarative UI, @AppStorage, @StateObject |
| **HotkeyMonitor** | Lens 3 (Platform Contracts) | `apple-platform-oracle.md` | §4.2 Entitlements — Accessibility permission |
| **BenchmarkRunner** | Lens 7 (Resource Contracts) | — | WER/CER/RTF measurement, resource usage tracking |

---

## Deep Dive: Which oracle sections apply to each subsystem

### AudioCapture → apple-platform-oracle.md

| Invariant | Oracle Section | Key Principle |
|---|---|---|
| 16 kHz mono float32 format | §4.2 Entitlements | Microphone permission required |
| No dropped buffers | §3.3 Background Tasks | Time budget — finite buffer |
| Latency ≤ T ms | §1.4 Instruments | Time Profiler to measure actual latency |
| Engine stop/start lifecycle | §3.2 UIKit/AppKit | View lifecycle equivalent for audio engine |

### MoonshineEngine → apple-platform-oracle.md

| Invariant | Oracle Section | Key Principle |
|---|---|---|
| Model loaded before inference | §1.4 Instruments | Allocations trace shows model memory |
| Input shape matches expected | §1.5 Swift Package Manager | Dependency contract — model file exists |
| Confidence check | §2.4 Error Handling | `try!` only when provably impossible |

### AppController → ostep-oracle.md

| Invariant | Oracle Section | Key Principle |
|---|---|---|
| Task cancellation | §1 CPU Virtualization | Preemption — caller can always cancel |
| 60s recording timeout | §1 CPU Virtualization | Timer interrupt — bounded execution |
| Weak self in closures | §2 Memory Virtualization | Memory isolation — no leak |

### AppController → apple-platform-oracle.md

| Invariant | Oracle Section | Key Principle |
|---|---|---|
| @MainActor UI | §2.2 Concurrency | Compiler-enforced main thread |
| State machine (idle/recording/transcribing) | §3.2 UIKit/AppKit | View lifecycle — state transitions |
| SIGUSR1 handler | §4.3 Launch Constraints | Daemon signal handling |

### Paster → apple-platform-oracle.md

| Invariant | Oracle Section | Key Principle |
|---|---|---|
| Clipboard restoration | §2.1 Memory | ARC — weak references, nil on dealloc |
| Cmd+V via CGEvent | §3.2 UIKit/AppKit | CGEvent lifecycle — keyDown/keyUp |

### ParakeetEngine → ostep-oracle.md + saltzer-schroeder-oracle.md

| Invariant | Oracle Section | Key Principle |
|---|---|---|
| IPC timeout | §1 CPU Virtualization | Bounded execution — timeout on read |
| Process lifecycle | §1 CPU Virtualization | Process isolation — separate address space |
| IPC boundary | Trust Boundaries | Cross-process input validation |

---

## Lens Application Summary

| Lens | Subsystems | What to check |
|---|---|---|
| **Lens 1: Relationship Arrows** | AppController, CLI, ParakeetEngine, Paster | Liveness (eventual termination), Ownership (ARC), Non-Interference (clipboard), Causality (state machine ordering) |
| **Lens 2: Deep Modules** | CapitalizationService, VocabularyService, VAD | Interface depth, information hiding, idempotency |
| **Lens 3: Platform Contracts** | AudioCapture, MoonshineEngine, AppController, HotkeyMonitor, SettingsWindow | MainActor, CoreML model loading, AudioUnit lifecycle, Accessibility, AppKit/UIKit conventions |
| **Lens 5: Data Quality** | MoonshineEngine, PunctuationService, VAD | Model input/output schema, confidence thresholds, drift detection |
| **Lens 6: Trust Boundaries** | ParakeetEngine, HotkeyMonitor | IPC boundary (Swift ⇄ Python), Accessibility permission |
| **Lens 7: Resource Contracts** | BenchmarkRunner, AudioCapture | WER/CER/RTF, memory usage, CPU budget |

---

## Cross-References

| voice-engine concept | Orbit concept | Why |
|---|---|---|
| AudioCapture buffer | `pkg/sandbox` shell timeout | Both enforce bounded execution (OSTEP §1) |
| MoonshineEngine KV cache | `pkg/tokenrouter` bucket state | Both cache pre-computed state for performance |
| AppController state machine | `pkg/circuitbreaker` state machine | Both have idle/active/error states with transitions |
| ParakeetEngine IPC | `pkg/dispatch` subprocess | Both manage external process lifecycle |
| VAD.isSpeech | `pkg/congestion` threshold | Both classify continuous signals against a threshold |