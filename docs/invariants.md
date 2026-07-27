# Voice Engine Invariants

Tensor equations for the voice-engine-swift codebase. Every invariant here must be
provably satisfied by the implementation or have a counterexample that reveals a bug.

---

## 1. Audio Pipeline

### 1.1 Format Invariant

```math
∀buffer ∈ AudioCapture: buffer.format = (pcmFormatFloat32, 16000 Hz, 1 channel)
```

**Enforcement:** `AudioCapture.outputFormat` is pinned to `pcmFormatFloat32`, 16000, 1 channel.
`AVAudioConverter` resamples from the device's native rate (e.g. 48 kHz) to 16 kHz.
Multi-channel inputs are mixed to mono before conversion.

**Violation:** If `converter` is nil or `AVAudioConverter.convert` returns `.error`, samples are
either dropped or appended at native rate (fallback path at line 211-215).

**Runtime assertions needed:**
- `outputFormat` must not be nil after `warmUp()`
- `converter` must not be nil after `warmUp()`
- Conversion status must be checked (currently: logged but not asserted)

### 1.2 Buffer Continuity Invariant

```math
∀recording R lasting T seconds: total_accumulated_samples ≥ T × 16000 × (1 - ε)
  where ε = acceptable dropped-frame ratio
```

**Enforcement:** AVFoundation's tap delivers frames via an installed tap on the input node.
The tap callback dispatches to a serial `DispatchQueue` labeled `voice.audio` (qos: userInitiated).
No backpressure mechanism exists — if the queue backs up, frames are dropped silently.

**Violation:** A dropped frame is invisible to the caller. `takeBuffer()` returns whatever was
accumulated, with no indication of gaps.

**Runtime assertions needed:**
- Frame counter or timestamp per-buffer to detect gaps

### 1.3 Latency Invariant

```math
∀buffer: time(tap_received) - time(audio_emitted) ≤ L_ms
  where L = 64 frames / device_sample_rate × 1000 ≈ 1.3 ms at 48 kHz
```

**Enforcement:** Buffer frame size is set to 64 via `kAudioDevicePropertyBufferFrameSize`.
Tap callback runs on the audio unit's real-time thread; samples are enqueued to a serial
`DispatchQueue` for processing.

**Violation:** The serial queue (userInitiated) can introduce unbounded latency if
`append(buffer:)` blocks on conversion or if the queue is starved.

### 1.4 WAV Write Invariant

```math
∀WAV file written: format = (PCM, 16-bit signed, 16000 Hz, mono)
```

**Enforcement:** `AppController.writeWAV(floats:to:)` always produces:
- sampleRate = 16000
- channels = 1
- bitsPerSample = 16
- PCM format (format tag = 1)

The RIFF header is constructed manually with little-endian encoding. Float32 samples in
[-1.0, 1.0] are converted to Int16 with asymmetric scaling (32767 positive, 32768 negative).
NaN and infinity are explicitly handled (mapped to 0).

**Violation:** If the RIFF header construction has an arithmetic error (wrong byteRate,
wrong dataSize), the WAV file is unplayable.

---

## 2. CoreML Inference (Moonshine)

### 2.1 Model Load Invariant

```math
∀inference call: model_loaded = true
```

**Enforcement:** `MoonshineEngine.transcribe()` checks `guard ready, let arch, let encoder,
let decoder` at entry and throws `.notLoaded` if missing. The `ready` flag is set only after
a successful `load()` which validates:
- encoder.mlpackage exists on disk
- decoder.mlpackage exists (stateful preferred, nonstateful fallback)
- weights/config.json exists and has required keys (NL, H, D, HID, S_MAX, S_ENC_MAX, ROT_DIM)
- id_to_piece.json exists and can be loaded as a tokenizer
- cos/sin tables can be loaded
- K/V projection weights can be loaded for each layer

**Violation:** If `load()` partially fails (e.g. one weight file missing), the engine
may be left in an inconsistent state. Currently, each load step is sequential and failure
at any point throws; no partial state survives.

### 2.2 Input Shape Invariant

```math
∀inference: input_shape = model_expected_shape
```

**Enforcement:**
- Encoder: audio input padded to 160000 samples (10 seconds at 16 kHz). Input shape is
  `[1, 160000]`. The encoder's expected input is read from `modelDescription.inputDescriptionsByName`.
- Decoder: fixed shapes for `input_ids [1,1]`, `attn_mask [1,1,1,S_MAX]`, `cos [1,1,1,ROT_DIM]`,
  `sin [1,1,1,ROT_DIM]`, `write_onehot [1,1,S_MAX,1]`.

**Violation:** If `makeMLArray` produces a shape mismatch, `encoder.prediction(from:)` throws.
This is caught by the caller and re-thrown as `.inferenceFailed`.

### 2.3 Encoder Output Bounds Invariant

```math
∀encoder output: S_enc ≤ S_ENC_MAX
```

**Enforcement:** `guard S_enc <= arch.S_ENC_MAX` after encoder forward pass. If violated,
throws `.inferenceFailed` with a descriptive message.

### 2.4 Confidence Check Invariant

```math
∀token produced: logit_value is checked (argmax) but NOT thresholded
```

**Enforcement:** The decoder loop uses argmax over the full vocabulary at each step.
No confidence threshold is applied — every non-EOS token is emitted. This means the model
can hallucinate with high confidence and the system will accept the result.

**Gap:** No confidence filtering exists. Low-confidence tokens are emitted as-is.
This is a known gap, tracked in the post-processing pipeline (PunctuationService might
clean up, but it operates on text not logits).

### 2.5 Long Audio Chunking Invariant

```math
∀chunk in transcribeLong: samples(chunk) ≤ 160000
```

**Enforcement:** `chunkRanges(sampleCount:)` produces ranges where each chunk is at most
`chunkSamples = 160000`. The function guarantees this by construction: `chunkEnd` is
`min(chunkStart + 160000, sampleCount)`.

```math
∀adjacent chunks A, B: overlap(A, B) ≤ 32000
```

**Enforcement:** Chunk step = chunkSamples - overlapSamples = 128000. Overlap is always
exactly 32000 samples, except for the final chunk which may be shorter.

```math
∀original A, B: new_audio_in_chunk ≥ 16000 (minChunkSamples)
```

**Enforcement:** `guard newAudioSamples < C.minChunkSamples { break }` prevents creating
a chunk with less than 1 second of new audio.

### 2.6 Cross-KV Cache Invariant

```math
∀K/V projection weight: loaded exactly once, cached for all subsequent inference calls
```

**Enforcement:** `kWeights`, `vWeights`, `kBias`, `vBias`, `posBiasK`, `posBiasV` are loaded
during `load()` and kept in memory for the lifetime of the engine. File-based fallback
(`buildCrossKVFile`) is used only if cached weights are nil (should never happen after
successful load).

---

## 3. MainActor / Swift Concurrency

### 3.1 MainActor UI Invariant

```math
∀UI operation: executing on @MainActor
```

**Enforcement:**
- `AppController` is annotated `@MainActor`
- `AppDelegate` is annotated `@MainActor`
- `SettingsWindow.show()` is annotated `@MainActor`
- NSStatusItem manipulation happens on `@MainActor`
- State changes (`state.didSet`) update the menu on the main actor

**Violation:** The `HotkeyMonitor` CGEvent tap callback dispatches to `DispatchQueue.main.async`,
not `await MainActor.run {}`. While functionally equivalent for serial execution, the Swift
concurrency checker cannot verify this.

### 3.2 Task Cancellation Invariant

```math
∀Task T started by AppController: T.checkCancellation() is called before continuing after an await
```

**Enforcement:** The transcription task calls `try Task.checkCancellation()` after buffer
retrieval and after the transcription subtask completes. Cancellation is also checked in the
hotkey handler (`transcriptionTask?.cancel()` on hotkey during transcription).

**Gap:** The background metadata save task (writing sidecar files, metrics, history at line
276-323) uses `Task.detached(priority: .background)` and does NOT check cancellation. This
task can outlive the cancelled transcription and continue writing files.

### 3.3 Weak Self Invariant

```math
∀closure capturing self: if closure outlives self, use [weak self]
```

**Enforcement:**
- `Timer.scheduledTimer` closure uses `[weak self]` (line 157)
- `AudioCapture.append` tap closure uses `[weak self]` (line 131)
- `DispatchSourceSignal` event handler uses `[weak self]` (line 75)

**Violation (potential):**
- `PunctuationService.compileOrCached` and `MoonshineEngine.compileOrCached` are
  synchronous and don't capture self.
- `ParakeetEngine` stderr handler captures `[weak self]`.

---

## 4. Daemon Lifecycle

### 4.1 Signal Handling Invariant

```math
∀SIGUSR1: handled exactly once, toggle recording state
```

**Enforcement:** `DispatchSourceSignal` is installed for SIGUSR1 with `SIG_IGN` first.
The signal source is retained (`signalSource`) to prevent deallocation. Handler toggles
between idle/recording/transcribing states.

**Violation:** If SIGUSR1 arrives during hotkey handler execution, the state machine does
not guarantee clean transitions. `handleHotkey()` is not re-entrant safe — a double-SIGUSR1
during transcription would try to cancel an already-cancelling task.

### 4.2 Termination Invariant

```math
∀termination: engine.stop() called, files closed, audio saved
```

**Enforcement:** `AppController.quit()` calls `NSApp.terminate(nil)`. The system sends
`applicationWillTerminate` to `AppDelegate` which nils the controller. There is no explicit
cleanup hook — `AVAudioEngine` is stopped in `finishRecording()` during normal flow, but
if termination occurs during recording, the engine may not be stopped.

**Gap:** No `SIGTERM`/`SIGINT` handler. `applicationWillTerminate` does not call
`capture.stop()` or flush pending writes.

### 4.3 Recording Timeout Invariant

```math
∀recording: duration ≤ 60 seconds
```

**Enforcement:** `maxRecordingSeconds = 60`. A `Timer.scheduledTimer` fires at 60s and
calls `finishRecording()`. The timer is invalidated when recording ends normally.

**Violation:** The timer fires on the main run loop. If the main thread is blocked, the
timer is delayed and recording exceeds 60s.

---

## 5. Memory (ARC)

### 5.1 Engine Lifecycle Invariant

```math
∀AVAudioEngine: if not recording → engine not running, engine.deallocatable
```

**Enforcement:** `AudioCapture.stop()` calls `engine.stop()` and sets `isRecording = false`.
The engine stays prepared (`engine.prepare()`) after stop to avoid hardware re-init latency.
The engine is a stored property of `AudioCapture`, which is a stored property of
`AppController`. It is deallocated only when `AppController` is deallocated.

**Gap:** The engine is never fully deallocated when not in use — it remains warmed up.
This is intentional for latency but means the audio hardware is always claimed.

### 5.2 CoreML Model Lifecycle Invariant

```math
∀CoreML model: loaded when needed, unloaded when not in use
```

**Enforcement:** `MoonshineEngine.load()` loads models and sets `ready = true`.
There is no `unload()` method — models stay loaded for the lifetime of the engine.
`PunctuationService` similarly never unloads.

**Gap:** Models are always resident in memory after first load. For a long-running daemon
this is intentional, but memory pressure is never released.

### 5.3 File Handle Invariant

```math
∀file handle: closed after use
```

**Enforcement:**
- `FileHandle(forWritingTo:)` in `writeMetric` and voice-history writing: `closeFile()`
  is called after each write.
- `BenchmarkRunner` uses `defer { try? resultsHandle.close() }`.
- `ParakeetEngine` closing is handled in `stop()`.

**Violation (potential):** `AppController.writeMetric` opens and closes a file handle per
metric write. If the app crashes between open and close, the handle is leaked (process death
reclaims it, but it's a code smell).

---

## 6. Post-Processing Pipeline

### 6.1 Punctuation Order Invariant

```math
∀transcription: punctuation_restore → capitalization → vocabulary → paste
```

**Enforcement:** `AppController.finishRecording()` applies post-processing in this order:
1. `PunctuationService.restore()` — insert punctuation into raw ASR text
2. `CapitalizationService.capitalize()` — sentence-start caps + proper nouns + pronoun "I"
3. `VocabularyService.process()` — user-defined vocabulary + app-specific commands
4. `Paster.paste()` — inject into frontmost app via clipboard + Cmd+V

**Violation:** If any step fails (throws), the remaining steps are skipped and no text is
pasted. The error is caught and logged but no fallback text is used.

### 6.2 Punctuation Invariant

```math
∀output of PunctuationService.restore(): input_words are preserved in order, only punct inserted
```

**Enforcement:** `idToLabel` maps to `["", ".", ",", "?", "-", ":"]` — only these characters
can be inserted. Reconstruction collects input tokens in order and appends punctuation after
each word. Label 0 = no punctuation.

**Violation:** Statistical model — mispunctuation is possible. The code structure guarantees
word order preservation and character set restriction, but placement is model-dependent.

### 6.3 Capitalization Idempotency Invariant

```math
∀text: capitalize(capitalize(text)) = capitalize(text)
```

**Enforcement:** The three-stage pipeline (sentence-start caps → proper noun dictionary →
pronoun "I") is designed to be idempotent. The pronoun `i → I` regex uses `\bi\b` with
`caseInsensitive`, so already-correct "I" is matched and replaced with "I" (no-op).

---

## 7. VAD (Voice Activity Detection)

### 7.1 Energy Invariant

```math
∀audio buffer: VAD.isSpeech(buffer) ∈ {true, false}
```

**Enforcement:** `VAD.isSpeech` computes RMS energy over windows and returns `true` if
the active window ratio exceeds `minActiveRatio`. No state, no side effects.

### 7.2 Boundary Invariant

```math
∀buffer with count < windowSize: VAD uses RMS over entire buffer
```

**Enforcement:** Guard at line 23: `guard samples.count >= windowSize` computes RMS on the
full buffer as a single window. This handles the degenerate case gracefully.

---

## 8. Text Paster (Non-Interference)

### 8.1 Clipboard Restoration Invariant

```math
∀paste: NSPasteboard is restored to prior state if Cmd+V fails
```

**Enforcement:** `Paster.paste()` saves the current clipboard string before overwriting.
If `CGEvent` creation fails (keyboard source, key-down, or key-up event), the clipboard
is cleared and restored to the saved string.

**Gap:** If Cmd+V fires but the target app does not process it (e.g., unfocused window),
the clipboard is permanently overwritten with the transcription text. No timeout-based
restoration exists.
