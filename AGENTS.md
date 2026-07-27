# voice-engine-swift - Local Dictation Engine

## Overview

Zero-latency, fully-local macOS dictation menubar app. Right Shift (via Karabiner) triggers mic recording; Moonshine-tiny (CoreML on ANE/CPU) transcribes speech and injects text into the focused app via AX insertion or clipboard-backed Cmd+V. No network, no Python at inference time.

## Architecture

- Swift Package Manager project
- CoreML model: Moonshine-tiny (Apple Neural Engine)
- Menubar app with recording indicator
- Karabiner integration for hotkey trigger
- Daemon for background persistence

## Build

```bash
swift build
swift run
```

## Related

- Karabiner profile "Orbit" maps Right Cmd (tap) to voice toggle
- Binary installed at ~/.local/bin/voice-engine
- Part of the jw ecosystem

## Agent skills

### Issue tracker

GitHub issues. See `docs/agents/issue-tracker.md`.

### Triage labels

Default Matt Pocock vocabulary. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context layout. See `docs/agents/domain.md`.

---

## Invariants

Tensor equations are in `docs/invariants.md`. The oracle map is in `docs/oracle-map.md`.

Before touching any subsystem, read the relevant invariants and their associated
oracle lens. Each invariant must be provably satisfied — if the implementation
violates one, that is a bug, not a suggestion.

### Quick reference

| Subsystem | Invariants | Oracle Lens | Oracle |
|---|---|---|---|
| AudioCapture | §1.1-1.3 | Lens 3 (Platform Contracts) | apple-platform-oracle §3.3, §4.2 |
| MoonshineEngine | §2.1-2.6 | Lens 5 (Data Quality) + Lens 3 | apple-platform-oracle §1.4, §1.5 |
| AppController | §3.1-3.3, §4.1-4.3 | Lens 1 (Liveness) + Lens 3 | ostep-oracle §1 + apple-platform-oracle §2.2 |
| Paster | §8.1 | Lens 1 (Non-Interference) | apple-platform-oracle §2.1 |
| PunctuationService | §6.1-6.2 | Lens 5 (Data Quality) | — |
| CapitalizationService | §6.3 | Lens 2 (Deep Modules) | ousterhout-oracle |
| VAD | §7.1-7.2 | Lens 5 (Data Quality) | — |
| ParakeetEngine | §4.1 (liveness) | Lens 1 + Lens 6 | ostep-oracle §1 + saltzer-schroeder |
| HotkeyMonitor | §4.2 | Lens 3 | apple-platform-oracle §4.2 |
| SettingsWindow | §3.1 | Lens 3 | apple-platform-oracle §3.1 |

### Known gaps

- **No confidence thresholding** (§2.4): Tokens with low logit values are emitted without
  filtering. This is a known quality gap.
- **No buffer gap detection** (§1.2): Dropped audio frames are invisible to the caller.
  No frame counter or timestamp is maintained.
- **No model unload** (§5.2): CoreML models stay resident after first load. No memory
  pressure relief.
- **No SIGTERM handler** (§4.2): Daemon does not flush on `SIGTERM`/`SIGINT`.
