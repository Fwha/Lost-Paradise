# Stage 5: remove PM4 work from native draws

## Scope and recommendation

Start by removing shader analysis from engine-fed material/character draws. They already carry engine captures but still enter the ordinary analysis pipeline. Engine prepass and shadow captures already bypass that analysis; their remaining opportunities are fixed-state capture, packet transport, and eventually guest command emission.

Do **not** begin by returning early from `0xeac430` or skipping state commits. Current captures depend on preparation inside that call, and translated draws inherit state emitted for surrounding native draws.

This is a read-only source study. No code was changed and no runtime measurements were taken. Savings below are hypotheses to measure.

References use the current checkout:

- **R** = `src/host/gpu/renderer.cpp`
- **P** = `src/host/pm4.cpp` — the walker is here, rather than `src/host/gpu/pm4.cpp`.
- **E** = `src/host/native/engine_capture.cpp`
- **H** = `src/host/hle_gnm_packets.cpp`

The stage definition is in [native-renderer.md](/home/fwha/lost-paradise-repo/docs/native-renderer.md:43). Read the Log chronologically: later entries supersede earlier statements about feed defaults, shadow alpha coverage, and matched shader variants. The engine readings describe progressively recovered behavior; their older “missing decoder” statements are not the current implementation.

## 1. Work still performed today

### Shared packet transport and register processing

Replacing a draw packet with an engine NOP does not remove its surrounding command stream.

With the default asynchronous processor:

1. `P:scan:512` walks the submitted packets, recursively flattens indirect buffers, handles waits, and copies other packets into queued chunks.
2. `P:analysisThread:646` calls `execute` with `tDry=true` and its own `gAnalysisRegs`.
3. The same chunk reaches the recorder, which calls `execute` again with `gRecordRegs`.
4. `P:execute:315` parses packet headers, counts opcodes, and processes `SET_CONTEXT_REG`, `SET_SH_REG`, and `SET_UCONFIG_REG` at `339–348`. These copy register payloads; context writes increment `ctxSerial`.

Thus the normal asynchronous configuration traverses retained packets in the scanner and both execution passes. `LPN_SYNC_SUBMIT` and `LPN_NO_ANALYSIS_THREAD` change this arrangement (`P:inlineAnalysis:39`, `P:queueStage:672`).

These costs are attributable to native **regions**, not always individual draws: setters are dirty-state driven and can serve several later draws.

The guest also still prepares the draw. `E:drawIndex:979` captures data, calls the original `gDrawIndex` at `1072`, then finishes scene captures through `fetchInstalled` at `1075`. The draw helper replaces only the final draw packet:

- Shadows: `H:sceGnmDrawIndex:68`
- Prepass: `H:74`
- Material/character feed: `H:81`

### Cost matrix

| Draw kind | Analysis and translated shader work | Recorder work still performed |
|---|---|---|
| Engine-fed material/character | Ordinary `DrawAnalysis`, whole-context comparison/hash, register launch construction, feed substitution, cached scalar replay or analysis, shader-module lookup on analysis misses, copied draw data, resource differences, resolve-ahead, translated pipeline prefetch | Native claim/routing, context snapshot for segments, native target/state conversion, image and buffer resolution, uploads, native pipeline lookup, write/dependency tracking |
| Accepted engine prepass | No `DrawAnalysis`, shader replay, translated shader lookup, or translated pipeline prefetch for that draw | PM4 acceptance checks; capture lookup; segment routing and context copying; targets/fixed state from registers; vertex/index/image resolution; native recording and tracking |
| Engine shadows | No `DrawAnalysis`, shader replay, translated shader lookup, or translated pipeline prefetch for that draw | Capture lookup; segment routing and context copying; depth target/raster/viewport/scissor from registers; buffer and optional alpha-texture resolution; native recording and tracking |
| PM4-claimed post/particle/prepass/character, and other PM4-native draws | Full ordinary analysis path before native acceptance, subject to cache/repeat shortcuts | Ordinary native routing/build/record path; translated fallback remains available on decline |

### Engine-fed material and character draws

`P:execute:380–394` reconstructs an **ordinary indexed `DrawCall`** from `kEngineFeedDrawTag`. It substitutes captured count/index address, overlays known fixed-state words through `applyFixed`, attaches `engineCheck`, and calls `P:draw:131`.

It does not dispatch directly to a native material/character builder.

The following still happens:

- **Analysis allocation/recycling and state hashing:** `R:onAnalyzeDraw:860–899` acquires a `DrawAnalysis`, compares all context words, copies/hashes them on change, and creates a pending job.
- **Launch and graphics-state construction from registers:** `R:prepareDraw:8295–8357` checks special modes/topology, constructs VS/PS launches and target export information, and prepares translated pipeline state.
- **Feed substitution:** `R:feed:8363–8420` looks up the capture and replaces launch user data. Shader code must match; attributes and SGPR coverage must suffice. Failure leaves the register-derived launches in place. The function begins from register user data, even though successful feeding requires coverage of the declared user SGPRs.
- **Shader execution analysis:** `R:runJob:8428–8482` invokes `analyzed` for VS and PS, copies per-draw data/buffers/images with `takeDrawPart`, and obtains shared native load maps.
- **Cache work remains:** `R:analyzed:8139` can reuse the previous launch. Otherwise `analyzedUncached:8177` validates code, runs `gcn::replay`, adopts a matching shape, or performs a fresh `gcn::analyze` through `analyze:8234`.
- **Translation is conditional, not per draw:** a fresh analysis calls `shader` under `shadersMutex_` (`R:8246–8249`). `R:shader:2771` checks its module cache; a miss translates at `2777` and loads/compiles SPIR-V through `module:2834`.
- **Translated-only preparation:** `R:runBatch:8110–8129` computes adjacent resource/data differences and resolves buffers ahead. `runJob` also calls `prefetchPipeline:8534`, which may hash graphics state, build binding/layout records, and queue a translated pipeline. It has no native-acceptance exclusion.
- **Recorder analysis consumption and checks:** `R:onDraw:1097–1123` takes the analysis, performs applicable upscaler/pass-map work and optional engine checks, calls `nativeClaimed`, chooses compare draws, and routes to a segment or the main recorder.
- **Claiming is cached:** `R:nativeClaimed:5300–5313` resolves the PS name/registry once per shader module after names become available. It is not a fresh archive lookup every draw.
- **Segment state copying:** `R:addToSegment:10377–10399` copies the entire context when `ctxSerial` changes, then stores `DrawRegs` and the analysis.
- **Actual native build:** `R:nativeBuild:5504–5603` resolves PS/VS textures, supplies constants by shader-load PC, resolves VS buffers/fetch slots and the index buffer, and decodes fixed state.
- **Recording and ownership:** `R:nativeDraw:5419–5477` manages shared/exclusive cache retries, calls `gpuWrote`, records the native pass, then calls `nativeDrawn`.

Successful native recording returns at `R:draw:8837/8839`, before translated `fastDraw`, `switchDraw`, and the full translated draw build. Therefore the waste is principally the analysis and preparation performed **before** this return, rather than a second translated draw.

### Engine prepass

`P:execute:356–379` first checks geometry-stage routing, capture usability, and every listener’s `enginePrepassAccepts`.

If rejected, it changes the NOP tag to `kEnginePrepassTag+1` and executes the ordinary indexed draw. This decision is shared between analysis and recording so their analysis queues stay aligned.

If accepted:

- The dry execution emits no analysis.
- Recorder execution calls `R:onEnginePrepass:5717`.
- It normally joins recorder segments with a null analysis, or drains segments for special modes.
- `R:recordDraw:1198` calls `enginePrepassDraw:5744` directly.
- The builder retrieves the capture and native claim, derives export swaps from target registers, calls `nativeTargets` and `nativeFixed`, supplies captured loads, resolves vertex/index buffers and alpha textures, marks writes, and records the prepass.

The captured prepass does **not** apply the material/character feed’s `applyFixed` overlay. Its targets and fixed state still come from `DrawRegs`.

The acceptance test at `R:enginePrepassAccepts:5732` is narrower than every possible later failure. Capture loss, buffer/image failure, or a final pass decline is logged as a lost draw at `5746–5749`; analysis has already been skipped. Future bypasses must improve this failure contract.

### Engine shadows

`P:execute:395–397` ignores the shadow marker during dry execution and invokes `onEngineDraw` during recording.

`R:onEngineDraw:5867` normally adds an analysis-free segment item; `R:recordDraw:1194` calls `engineDraw:5883`.

Remaining work includes:

- Capture lookup and cache-lock retries.
- Depth attachment lookup from PM4 registers.
- Depth/stencil control, topology, raster/cull/winding conversion.
- Viewport/depth range and all applicable scissors.
- Vertex/index buffer resolution.
- Alpha texture resolution for captured alpha-tested casters.
- Native shadow recording and write/dependency bookkeeping.

Both opaque and eligible alpha-tested stage sites are captured (`E:drawIndex:1045–1063`). The alpha sampler remains a checked-run constant rather than an engine-captured sampler (`R:5977–5980`).

### PM4-claimed post, particle, prepass and character draws

All use the ordinary analysis path described above. The difference is their input source: no successful material/character engine feed substitutes their launches.

Their native entry points are:

| Pass | Acceptance/recording entry | Dependency that prevents accepting by PS name alone |
|---|---|---|
| Post | `native/post.cpp:Post::draw:2107` | Role-specific VS/shape, targets, depth/stencil, blend, constants and texture requirements |
| Particle | `native/particle.cpp:Particle::draw:2563` | VS variant, instance fetch semantics, VS textures, topology expansion, raster state; RBF is compare-copy only |
| Prepass | `native/prepass.cpp:Prepass::draw:1007` | VS/layout, PS input routing, upscaler, bias, attachments, blend/stencil, instance count and topology |
| Character | `native/character.cpp:Character::draw:5050` | Variant, constants/palette/deformation data, fetch layout, textures, blend/stencil, unmatched restrictions |
| Shadow / AA | `native/shadow.cpp:216`; `native/aa.cpp:193` | Their own state and geometry restrictions; AA also interacts with upscaler replacement |

These acceptance predicates must remain authoritative. A registry claim means “try this pass,” not “safe to discard the original draw.”

### Compare bookkeeping

Always-on translated fast-path comparisons and optional native comparison are distinct costs.

- `runBatch` computes `compareResources`/`dataAlike` for ordinary analyses even when they later draw natively (`R:8112–8125`).
- `LPN_ENGINE_FEED_CHECK` analyses the register launches as well as fed launches and compares their results (`R:8442–8481`).
- Scene/fixed/prepass checks run at `R:1102–1105` and `8831`.
- `LPN_NATIVE_COMPARE` selects a limited set **before routing** (`R:1111–1114`, `compareChoose:6555`).
- `nativeCompare:6563` builds the draw, copies attachments, renders native output into copies with `compareCopy=true`, then the translated draw executes on the real attachments. `runCompare:6635` compares afterward; `compareReport:6676` reports results.

Engine prepass is disabled for native compare by the frame policy at `R:1348`. Existing compare behavior must not be assumed to validate every engine bypass automatically.

## 2. Dependencies that block removing more work

### PM4 state is still part of the native draw contract

`R:nativeTargets:5608–5686` reads:

- Color mode, target mask and shader mask.
- Color base, format, pitch/slice, component layout.
- Per-target blending and blend constants.
- Depth/stencil format, address, extent, control, operations, reference and masks.
- Viewport and screen, generic, window and viewport scissors.

`R:nativeFixed:5689–5710` additionally reads PS input controls, clip convention, viewport transform/depth range, topology, cull/winding and depth-bias enable. Engine shadows implement a corresponding register decoder at `R:5906–5952`.

`EngineFixed` is a **partial known-word snapshot**, not a complete register image ([engine_capture.h:101](/home/fwha/lost-paradise-repo/src/host/native/engine_capture.h:101)). `P:applyFixed:56` preserves unknown words from PM4 and changes the shared effective register state.

Concrete gaps include:

- Window and generic scissors have no recovered engine source (`E:captureFixed:415–416`).
- Disabled attachment fields and higher blend controls can be inherited.
- Only the emitted prefix of PS input controls is captured (`E:fetchInstalled:629–634`).
- Pass-default values are conditional on the ordinary list path (`E:captureFixed:428–445`).
- Material/character feed completion currently reads the installed fetch pointer and whole staging tables **after original drawIndex** (`E:fetchInstalled:597–663`).

The whole-context hash at `R:880–885` and context copies at `10390–10395` retain dependencies even on words without native semantics. Replace these for native records; do not narrow the translated state key globally.

### Surface ownership and resource resolution remain necessary

`R:gpuWrote:4826` distinguishes GPU render-target contents from CPU reuse of the same guest address, samples memory ownership, and can advance `imageGen_`. Skipping it can make a later texture lookup choose stale target contents or guest memory.

`R:nativeDrawn:5487` records written/sampled images and invalidates pipeline/descriptor/fast-draw bindings. Preserve this transition when a translated draw follows a native draw.

Removing scalar replay does not remove the need to resolve guest descriptors into live Vulkan resources. Optimize descriptor decoding and repeated lookup separately, with resource-generation validation.

### Barriers and ordering belong to the shared renderer

`NativeGpu::beginRendering` joins an existing native or translated pass only when targets and dependencies permit (`R:5378–5409`). It uses sampled/written image sets and barriers.

`R:fullBarrier:2160` and `barrier:2166` protect copies, clears, dispatches and uploads. `onMemoryWrite:1224` drains recorder segments before CPU-visible mutation; `onDmaCopy:1246` distinguishes GPU-ordered copying from CPU copying.

Native records must retain their original place among these operations. Grouping all native draws at pass start/end is unsafe for blending, stencil, depth, feedback and intermediate targets.

### Clears and metadata are not ordinary native draws

`R:noteMetadata:8677` associates HTILE/CMASK addresses with a surface and clear values. `fastClear:8694` translates metadata fills into actual Vulkan clears.

Today associations are established in the **full translated draw path**:

- CMASK: `R:8906–8908`
- HTILE: `R:8939–8942`

Successful native returns occur before these lines; `nativeTargets` does not perform equivalent registration. Existing native execution can therefore depend on associations established elsewhere or earlier. This is a dependency to investigate, not evidence of a currently observed bug.

Also preserve:

- Clear-producing compute work and `fastClear` invocation (`R:8660–8662`).
- Explicit depth-clear behavior (`R:9139`).
- Special-mode filtering at `R:8822–8823`.
- CPU readbacks, including auto-exposure data, through `writeBack:8772`.

Move metadata registration to an explicit attachment/pass operation before suppressing the translated draws that previously established it.

### Queries, labels and flips require a separate contract

The inspected walker has no implemented guest occlusion-query or predication path. `EVENT_WRITE` currently logs and breaks (`P:452–456`); other unhandled opcodes reach `default` (`P:502`). Do not describe guest queries as already preserved by a native bypass.

Inventory actual query/report/predication packets and guest consumers before removing a region. Unknown query activity disqualifies that region until implemented or proven irrelevant.

Host timestamp queries are separate: batch profiling uses `R:796–799`; draw timing uses `R:1403–1421` and `1156–1164`. Retain equivalent instrumentation for new record kinds.

Fences currently signal **after prior GPU work**, through `P:endOfPipe:298`, `P:afterGpuWork:290`, and `R:afterGpuWork:2149`. Labels can authorize guest memory reuse. Immediate acknowledgement is unsafe while native or translated GPU work still reads that memory.

## 3. Verification and measurement rules

All switches below are **proposals**, unless explicitly identified as existing.

Every step gets:

- `…_CHECK=1`: retain reference execution; compare candidate records or isolated output.
- `…_DRAW=0` by default: separate control for using the verified implementation in the visible render.
- A steady overlay label, for example `S5 MATERIAL: CHECK / REFERENCE SHOWN`, with coverage and failure counts. Never blink or alternate frames for A/B comparison.

A failed or incomplete check must not automatically enable drawing.

For output validation, first compare the new bypass against the current verified native implementation: a transport/decoding optimization should reproduce that implementation exactly. Separately retain translated comparisons and their documented role-specific numerical differences. Depth, stencil, resource identities and ordering require exact checks where applicable.

Run check workloads off screen first. Candidate rendering needs separate attachments, temporal history, surface ownership and resource-cache state; sharing only the images is insufficient if candidate allocations or write marks perturb the reference renderer.

### Existing `LPN_PROFILE` measurements

`R:Profiler:592` and `reportProfile:1480` provide:

| Area | Existing measurements |
|---|---|
| Time slots | `renderer`, `analyze`, `shader-lookup`, `tex-read`, `tex-upload`, `pipeline`, `gpu-wait`, `bind`, `launch`, `analysis-wait` |
| Analysis | Analyses, hits, repeats; launch misses by shader/submission/user data/other; differing user-data words; fast-replay statistics |
| Native adapter | Drawn, declined, retried; build/record/total summed time (`native[0..5]`) |
| Pass/dependency work | Pass counts and sizes, target/feedback/store/other reasons, depth/color feedback, barriers, native-opened passes |
| Recorder concurrency | Segments, summed worker time, drains by cause/time, ahead waits, lock counts/waits/time, shared retries |
| Resources | Texture checks/uploads/bytes, VRAM copies/allocations/evictions, image misses/generation changes, resolve-ahead and memory imports |
| Frame/GPU | FPS, mean/worst frame time, frames over 17 ms, batch `gpu-busy`, DMA and flushes, pipeline builds/waits |

Limitations:

- Native adapter counters are collected in `nativeDraw`; direct engine prepass/shadow builders bypass that scope.
- `calls` is not a complete census of all native engine draws.
- `nativePasses` counts passes opened by native draws, not draw totals by native pass.
- Timers overlap and worker time is summed. Their sum is not frame latency.

Feed capture/feeding costs already have a separate report at `R:8414–8418`. `LPN_ENGINE_TIMING` measures shadow-loop/commit/drawIndex costs. The Log records under 0.1 ms/frame potential from skipping the measured caster commit/draw work; do not prioritize that ahead of thousands of analysed material draws.

Add per-kind/per-role counters and timers for:

- Scanner/dry/record packet bytes, opcodes, register words and copies.
- Context comparisons/hash bytes and segment snapshot bytes.
- Native candidates, fully accepted draws, declines and fallback reasons.
- Scalar replay/analysis, translated module lookup/build and pipeline prefetch.
- Resource differences/resolve-ahead versus native resource resolution.
- Direct record build, capture/preparation/emission, queue/backpressure.
- Metadata registrations/clears, ownership transitions and dependency edges.
- Compare cost, capture loss/generation mismatch and blocked presentation.

Merge/reset them through the existing worker-profile machinery (`R:mergeAnalysisProfile:1466`, `mergeRecorderProfiles:10496`, `addProfile:10510`).

Measure identical saves/cameras and repeatable routes with fixed resolution, upscaler and thread settings. Warm caches first. Use `LPN_PROFILE=1` and F10 marks; measure performance in a separate run with checks disabled. Report coverage alongside savings, per-frame time and per-draw cost, plus worst-frame behavior and thread CPU usage.

## 4. Small steps, ordered by savings relative to risk

### Step 0 — establish a safe census and presentation boundary

**Change:** add the per-kind counters above and immutable draw sequence IDs. Add a reference-only presentation mode and isolated candidate replay.

**Check:** proposed `LPN_STAGE5_CHECK=1`; verify draw counts/order, capture lifetimes and zero candidate writes into reference resources. Exercise every existing engine marker and its fallback.

**Visible control:** `LPN_STAGE5_DRAW=0`; overlay `S5 BASELINE: REFERENCE`.

**Measure:** identify whether material analysis, packet processing, native resource resolution or game-side capture is the actual bottleneck. This step enables all subsequent decisions.

### Step 1 — stop translated-only preparation for fully accepted native draws

**Change:** introduce a side-effect-free native acceptance/preparation result. Initially retain shader analysis, but omit translated pipeline prefetch, translated resource differences and translated resolve-ahead for draws guaranteed to use a prepared native draw.

Target `R:prefetchPipeline:8534` and `runBatch:8112–8129`.

Start with one verified material variant. Do not skip work merely because `nativeClaimed` returns true. Handle pipeline readiness, resource availability, recorder-ring capacity and pass declines before committing to the optimization. Until acceptance is complete, retain the existing work.

**Check:** `LPN_NATIVE_PREP_CHECK=1` computes both classifications; compare prepared inputs and resulting output off screen. Force native decline, cold pipelines and constrained rings to test fallback.

**Visible control:** `LPN_NATIVE_PREP_DRAW=1` only for verified variants; overlay `S5 PREP: ON, n DRAWS`.

**Measure:** translated prefetch requests/builds, resource-diff/resolve-ahead time, native build time and fallback latency. Expect modest savings with comparatively low semantic risk.

### Step 2 — bypass scalar replay for engine-fed materials, one shader pair at a time

**Change:** add an engine-native material record analogous to `EnginePrepass`. Decode the exact constants, fetch inputs, buffers, textures and samplers consumed by one material variant directly from the captured engine stages.

Keep the PM4 marker and register-derived fixed state initially. This isolates the largest likely saving from transport changes.

Start with a frequent, simple verified material pair; expand by measured draw count. Then implement character variants separately, preserving palettes, deformation data, conditional loads, texture types and blend/stencil behavior.

For eligible draws, bypass `onAnalyzeDraw`, `prepareDraw`, `feed`, `runJob`, load maps, translated modules and prefetch. Keep native resource resolution and shared renderer tracking.

**Check:** `LPN_ENGINE_MATERIAL_CHECK=1`, then `LPN_ENGINE_CHARACTER_CHECK=1`. Retain the original analysed draw; compare load values by PC, fetch slots/formats, descriptor words, index range and final native inputs. Render the direct-record candidate only into isolated targets.

Existing `LPN_ENGINE_FEED_CHECK` is supporting evidence, not sufficient proof: it compares two analysed launches, not a new direct decoder.

**Visible controls:** `LPN_ENGINE_MATERIAL_DRAW=<roles>` and `LPN_ENGINE_CHARACTER_DRAW=<roles>`, default empty. Overlay lists enabled roles and fallback coverage.

**Measure:** analyses/replays/modules/prefetch removed per accepted draw; added capture/decoder cost; native resource-resolution cost; recorder and analysis CPU time. Retain a fallback before dropping analysis for unsupported variants.

### Step 3 — replace native PM4 state reads with complete compact snapshots

**Change:** build an immutable native fixed-state/pass snapshot instead of overlaying `GpuRegs`.

First implement a private engine-owned register-compatible snapshot for comparison. Then convert it to the compact fields actually consumed by native passes. Resolve window/generic scissors and inherited state through validated setter tracking or recovered CPU sources.

Track state by Gnm context and command-buffer generation, including initialization and rollover. Observe both shader **set and update** calls and partial writes; a TLS “latest shader” is insufficient ([remaining-registers.md:77](/home/fwha/lost-paradise-repo/docs/engine/remaining-registers.md:77)).

Migrate engine material, prepass and shadows separately. Preserve the translated register banks unchanged.

**Check:** `LPN_ENGINE_STATE_CHECK=1` builds native inputs through both snapshot and PM4 state. Compare every consumed field, effective scissor, target identity, export mapping and state key. Poison unprovided snapshot fields in offline tests to reveal accidental PM4 fallback.

**Visible control:** `LPN_ENGINE_STATE_DRAW=<kind>`; overlay `S5 STATE: ENGINE, UNKNOWN=0`.

**Measure:** context hash/copy bytes and conversion time. Engine prepass/shadows should lose segment context copies; direct material records should avoid whole-context analysis hashing entirely.

### Step 4 — make attachment lifecycle and clears explicit

**Change:** factor attachment registration, metadata association and clear execution into shared ordered operations used by both paths. Preserve effective descriptor preparation, clear values, CPU/GPU ownership and resource generations.

Register metadata at the correct binding/lifecycle boundary, not incidentally when a translated mesh reaches the full draw path. Keep compute clears and utility draws until each has an explicit replacement.

**Check:** `LPN_ENGINE_PASS_CHECK=1` compares attachment/metadata/clear/readback event logs and isolated pass outputs. Cover first use, resize, address reuse, depth-only targets, mixed draws and auto exposure.

**Visible control:** `LPN_ENGINE_PASS_DRAW=1` for verified pass types; overlay `S5 PASSES: VERIFIED`.

**Measure:** registration/clear counts, resource lookup time, image generations and barriers. Primary value is correctness and enabling later suppression.

### Step 5 — carry native records outside PM4, preserving exact order

**Change:** add a typed submission stream containing native draws, retained PM4 spans, copies/clears, waits, labels and flips.

At each existing emission point, record the native event at the corresponding command-buffer position. At submission, splice it into the same ordered execution stream. Associate side records with command-buffer identity, generation and offset; account for indirect-buffer traversal and repeated execution.

Initially retain surrounding setters. Remove only engine NOP transport and repeated walking of native draw markers. Batch records into existing recorder segments; do not drain per native draw.

**Check:** `LPN_ENGINE_QUEUE_CHECK=1` runs the original PM4 route as reference and compares flattened operation order, draw IDs, memory mutations and dependency edges. Test nested indirect buffers, buffer rollover, multiple contexts, queue backlog and capture retention.

**Visible control:** `LPN_ENGINE_QUEUE_DRAW=1`; overlay `S5 QUEUE: TYPED`.

**Measure:** packet bytes and scan/dry/record time removed, queue cost, segment/drain counts and capture-loss counters. Require no added per-draw drains.

### Step 6 — suppress guest register emission for verified native regions

**Change:** preserve CPU preparation while suppressing only proven GPU packet emission. Separate “engine desired state” from “state actually emitted for translated execution.”

Do not discard an arbitrary range of `SET_*` packets: a native draw’s setters may establish state used by a later translated draw. Before entering translated fallback, emit or restore all required effective state, even if the engine’s ordinary dirty cache believes it already emitted it.

Start with a region whose entry/exit state is fully known. Keep synchronization, uploads, clears and unknown packets.

**Check:** `LPN_ENGINE_EMIT_CHECK=1` generates the old stream into scratch storage and compares its effective state/side effects with the suppressed stream plus restoration. Explicitly test native → translated → native transitions and settings changes.

**Visible control:** `LPN_ENGINE_EMIT_DRAW=<regions>`; overlay `S5 EMISSION: n REGIONS`.

**Measure:** guest emission time, register words, transport bytes and restoration cost. Expand only where net CPU savings remain after restoration.

### Step 7 — return early from selected draw loops

**Change:** after preparation dependencies have been reproduced, return from selected engine draw operations with a complete native record already queued.

Current material feed cannot simply skip original drawIndex: `fetchInstalled` depends on its installed fetch state and updated tables. Reproduce those semantics first.

Begin with fully understood draw commands while still executing surrounding state/upload commands. Whole-root bypass comes later: lists are ordered state programs with nested sequences and cleanup, not independent mesh arrays ([draw-command-lists.md](/home/fwha/lost-paradise-repo/docs/engine/draw-command-lists.md:1)).

Extend non-list post/particle origins independently. Full-screen post can avoid much generic analysis, but its draw count is smaller; particles require broader geometry/instance handling.

**Check:** `LPN_ENGINE_RETURN_CHECK=1` executes original preparation into a scratch command sink and compares CPU state changes, native records, buffer allocations and synchronization events. For root bypass, also compare cleanup and deferred-root routing.

**Visible control:** `LPN_ENGINE_RETURN_DRAW=<sites>`; overlay names the enabled sites.

**Measure:** guest loop/preparation/emission time and total frame latency. Preserve the existing low-priority status of caster commit skipping unless new measurements overturn the Log’s result.

### Step 8 — finish the fences/flips-only path

**Change:** only after ordinary rendering, UI, required compute, clears, readbacks and query behavior have replacements, stop generating their GPU commands. Keep explicit translated islands for unreconstructed minigame paths.

Prebuild native pipeline variants outside gameplay. Native passes currently still look up/create pipelines through functions such as `material.cpp:5312`, `character.cpp:5461` and `shadow.cpp:540`. An unseen variant must cause safe fallback or loading-time preparation, never a missing visible draw.

**Check:** `LPN_ENGINE_CONTROL_CHECK=1` compares label values, interrupt order, waits, readbacks, flip order and resource-retirement events against reference execution.

**Visible control:** `LPN_ENGINE_CONTROL_DRAW=1`; overlay `S5 CONTROL: NATIVE / FALLBACK=n`.

**Measure:** residual PM4 bytes/opcodes, runtime native pipeline builds, CPU wait time and GPU completion latency.

“Answer fences at once” requires owning or copying all data whose reuse the label authorizes. Retain genuine GPU-completion labels for outstanding native work and readbacks. Removing PM4 does not remove synchronization.

## 5. Flash/flicker and synchronization risks

| Failure | Consequence | Required protection |
|---|---|---|
| Wrong targets, scissors, export layout or blend state | Full-screen corruption, bright frames or missing layers | Exact state checks and isolated candidate output |
| Missing depth/normal draws | Unstable material depth tests, SSAO, shadows and outlines | Validate dependent passes and complete frames, not just the changed draw |
| Missing/repeated clears or stale metadata | Old-frame contents and intermittent bright surfaces | Ordered attachment/metadata/clear records, including first use and reuse |
| Capture overwrite or incomplete publication | Missing geometry or unrelated constants | Strong record ownership through execution; generation checks and backpressure |
| Candidate allocations advance shared `imageGen_` | Reference texture memo invalidation and flicker | Separate candidate cache/ownership state; preallocate compare resources |
| Extra compare drains | Changed scheduling and rendering behavior | Keep selection before routing and bounded sampling |
| Native draw reordering around translated work | Wrong blending, stencil, depth or feedback | One ordered operation stream and unchanged dependency rules |
| Missing binding invalidation after native/secondary work | Later translated draws reuse wrong viewport/descriptors/pipeline | Preserve `nativeDrawn` and segment-boundary invalidation (`R:10452–10460`) |
| Premature fence/label | Guest overwrites buffers still in flight | Completion-based retirement or owned immutable copies |
| Incomplete temporal isolation | Candidate errors contaminate later reference frames | Separate histories and complete dependent candidate rendering |

The Log records white flashes from compare changes and glow/outline flicker from allocation/routing effects. Those are demonstrated hazards.

The current flash guard is **not a safety guarantee**. `hle_videoout.cpp:160–180` samples pixels every 16 positions, uses an average brightness threshold, and holds at most eight consecutive changed frames. It can miss local flashes and eventually display persistent corruption.

For this study’s implementation sequence:

1. Run unverified candidate rendering off screen.
2. Keep reference presentation independent of candidate resources and caches.
3. Never alternate reference/candidate frames for comparison.
4. On candidate failure, continue the reference; if reference validity is uncertain, retain the last known-good frame without an eight-frame timeout.
5. Enable visible execution only for explicitly verified roles/sites/configurations, with steady status text and safe fallback for everything else.

Stage 5 is complete for a native region only when it produces no guest GPU commands, creates no `DrawAnalysis`, performs no GCN replay/translation, reads no PM4-derived draw state, and preserves all externally observable ordering, memory and completion behavior.

## Capture cost study (2026-11-30)

Busy town, Fwha's runs with `LPN_PROFILE=1`:

| Run | fps | capture on the game's threads |
|---|---|---|
| Captures on (feed, prepass, shadows) | 48-55 | feed ~530 ms/s + prepass ~400 ms/s (not counted before) |
| `LPN_ENGINE_FEED=0 LPN_ENGINE_PREPASS=0 LPN_ENGINE_SHADOWS=0` | 57-66 | none (hook not installed) |
| Prepass pair cache, one fault guard per step, striped ring locks, flat loads | ~53 | feed ~480 + prepass ~290 ms/s |
| Same with a larger glibc tcache (`GLIBC_TUNABLES`) | 54-56 | ~650 ms/s in all |

Part timers (`[prof] engine capture ms/s`): allocating and freeing the captures cost about as much as
decoding them, and the scene capture's decode before and table copy after drawIndex are the largest
parts. Even allocation-free, the decoding alone runs on the threads the game's main thread waits on,
and costs more than the PM4 analysis it spares (which runs on the renderer's own workers). So the
three captures are off by default; `LPN_ENGINE_FEED=1`, `LPN_ENGINE_PREPASS=1` and
`LPN_ENGINE_SHADOWS=1` turn them back on. A capture that is to come back on by default must move its
decoding off the game's threads and copy only what the game is about to overwrite.
