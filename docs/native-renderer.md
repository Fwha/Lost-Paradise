# Native renderer

The graphics layer is being rewritten the way [GR2port](https://github.com/junminlee2004/GR2port)
rewrote Gravity Rush 2's: the game's frames are drawn by our own Vulkan renderer, pass by pass,
with handwritten GLSL that recreates what the game's GCN shaders draw. The game's PS4 command
buffers, the PM4 command processor's draw replay and the GCN-to-GLSL recompiler go away at the
end. This file is the plan and the log of what has moved over.

## What GR2port does

- Hooks the game's frame graph (one function its draw thread calls each frame) and, at its entry,
  reads the frame's scene straight from the engine's CPU-side data: draw lists, meshes, materials,
  bone palettes, lights, cameras. That scene goes into a ring of packets.
- A render thread of its own draws each packet with its own passes (world, characters, shadows,
  fog, water, particles, bloom, tonemap, UI), its own pipelines (all built at boot and cached) and
  its own swapchain.
- The game's per-item draw loops return at once, so it never builds GPU commands for the world.
  Nothing executes command buffers: the GPU writes the game's CPU waits on (frame counters,
  labels) are made at the moment the game asks for them, and a flip goes straight to the
  presenter.
- The screen drawing (UI) is still built by the game and captured from its packets.

## Why Lost Paradise moves over in stages

Lost Paradise's engine (the `pxd` engine with the `devil` shader set: about 3,000 shaders in
`data/shader/sh_devil_ps4.par`, plus `mars_shader_ps4.par` and the particle sets) has far more
passes than one change can rebuild: cascaded and per-character shadow maps, the G-buffer,
deferred lights, SSAO, reflections, glow and glare, focus blur, haze, the sea, crowds, toon
edges and hatching, particles, the UI, and minigame targets (karaoke, mahjong, golf, batting,
the print club). GR2port's renderer is about 43,000 lines. So passes move one at a time, and
every step leaves a game that plays:

- The current renderer (PM4 replay with recompiled shaders) stays as the fallback. A draw that no
  native pass claims is drawn by it, as today.
- A native pass claims the game's draws of one pass (found by the names of their shaders) and
  draws that pass itself into the same render target images, so passes before and after it
  don't notice.
- PC Settings > Renderer (`renderer = native | translated` in `lpn-display.ini`) switches every
  native pass off for A/B comparison.
- Each pass is checked against the translated one on the same frame.

## Stages

0. **Groundwork** (first change):
   - Shader names. At start the host indexes the game's four shader archives and names every
     shader the game binds (`ps_aa_filter2`, `csdw_cas0_c0_skin[pt]`...) by its code. The frame
     trace and the pass map use these names.
   - Pass map (`LPN_PASS_MAP=1`): every 10 seconds, one frame's passes in order, each with its
     targets (address, size, format), draw count and shader names, written to
     `lpn-captures/passmap-<frame>.txt`. This is the map the later stages work from.
   - The native pass framework (`src/host/native/`): passes, the registry that matches draws to
     them, a pipeline and GLSL toolkit of its own, and the setting.
   - First native passes: the self-contained full-screen passes at the end of the frame, written
     from the disassembly of the game's shaders.
1. **Draw state from the engine.** Hook the engine's state commit (0xeabdb0, the Gnmx-style
   constant update before every draw) and its draw calls (0xeac430, the auto-index draws) so a
   native pass gets textures, buffers and constants from the engine's state block, not from PM4
   and scalar-code replay.
2. **Scene capture.** Find the frame's render entry and the draw-command lists behind about 60% of
   all draws (0xea3f40), and capture meshes, materials, matrices and bone palettes into a scene
   ring at the frame's start, as GR2port does. Native shadow maps and G-buffer with handwritten
   material shaders per shader family (the archive's names group them: `csdw_*` shadow casters,
   ...).
3. **Lighting and post.** Deferred lights, SSAO, reflections, glow, glare, focus blur, haze; SMAA
   gives way to DLSS/DLAA natively.
4. **Characters, effects, UI.** Skinning, toon edges and hatching, particles, the sea, crowds;
   the UI captured from the game's packets.
5. **No more GPU commands.** The game's draw loops return; fences and flips are answered at once
   (the PM4 walker keeps only those); pipelines are all built at boot; the recompiler stays only
   for whatever minigame pass has not been rebuilt.

## Log

### Stage 0 (groundwork)

- `native/shader_names`: at start the host indexes the four archives (2,867 distinct programs in
  3,881 entries) on a thread of its own. A program's key is an FNV-1a hash of its code from the
  `ff 03 eb be` start up to and including the `OrbShdr` footer; the same bytes are read from
  guest memory at a bound shader's address, cached by address and the first 64 bytes. Checked
  offline: the renderer's SMAA hashes are `ps_aa_filter_edge2`, `ps_aa_filter_scan_edge2` and
  `ps_aa_filter2`. F12 traces now name each draw's shaders.
- `native/pass_map`: `LPN_PASS_MAP=1` (every 10 s, or `=<seconds>`) and every F12 capture write
  `passmap-<frame>.txt`: passes split where the render targets change, each with its targets and
  runs of draws by shader pair (`12x vs_x.vso | ps_y.pso`) and dispatches.
- `native/native.h`: `Pass` (claims pixel shaders by name, draws a `Draw` with a `Gpu`, may
  decline), `Draw` (targets, state, the pixel shader's textures by the pc of their first sample and
  its scalar loads by pc) and `Gpu` (device, shaders from GLSL, recording in order). The adapter is
  `nativeClaimed`/`nativeDraw` in `gpu/renderer.cpp`: claimed draws are never put on recorder
  threads, the pass records between two full barriers outside any render pass, and the renderer
  then forgets what it had bound and marks the targets written.
- `native/aa.cpp`: the game's MLAA (edges, blend weights, blend) in handwritten GLSL from the
  disassembly. It only runs with the Upscaler off (with one on, DLSS/FSR replace those draws).
  It declines a draw with blending, depth or stencil, more than one target, anything but one
  3-vertex rectangle, or a viewport other than the whole picture, and logs why once. Open: the
  rectangle's own vertices are not checked (the upscaler path assumes the same full-screen draw);
  the game's fp16 round-toward-zero export is not reproduced.
- PC Settings > Native Renderer (`renderer = native | translated`), applied at the next frame.
- The game's MLAA writes the edge pixels into the stencil (DB_DEPTH_CONTROL 0x771, ref 0x40)
  and runs weights and blend only there (0x571); the blend writes over the scene in place. The
  native passes attach the depth/stencil buffer and keep that state.
- 2026-11-19: confirmed in play at 2560x1440 (Upscaler Off): all three drawn natively, the
  picture as before.

### Stage 1 (draw origins)

- Every draw carries the engine code that drew it (`native/draw_origin.h`: three return addresses
  above the Gnm draw wrappers, written as a NOP into the space the game reserves ahead of each
  draw packet); pass maps list them. `docs/frame-map.md` is the first frame mapped with them.

### Stage 2 (shadow maps, first part)

- `native/shadow.cpp`: the casters of the sun's cascades and the near maps
  (`vs_shadowmap_normal[_pt]` + `ps_shadowmap[_pt][fp32][bias]`, about 500 draws a frame) in
  handwritten GLSL: vertices pulled from the game's buffers through the analysis's fetch slots,
  the matrix chain folded into one matrix, the game's slope bias and alpha test. Works with the
  Upscaler on too.
- Native draws now share render passes (`Gpu::beginRendering`) and take part in the translated
  path's barrier tracking. Still drawn from the game's draws; switching the game's shadow code
  off and drawing from captured scene data comes next.

### Stage 2 (shadow maps from the engine)

- Skinned casters (`vs_shadowmap_skin`) natively: four bones from the palette, the floor-relative
  translation blend.
- `native/engine_capture`: a hook on the engine's drawIndex (0xeac430) reads each stage shadow
  caster draw of 0xa51100 from the Gnm context's state block (vertex buffer +0x288, stride in
  +0x298, capacity +0x294, index buffer +0x688/+0x690, view constants' V# +0x20c8). The casters'
  list, mesh ranges and batching are in `docs/frame-map.md`'s engine notes and the commit history.
  `LPN_ENGINE_CHECK=1` compares every capture with the draw the game sends (3000 of 3000 matched in
  Fwha's runs; offsets 0, the camera always subtracted, 3-float positions).
- The stage's opaque casters (sites 0xa5177a, 0xa518fe) are now drawn from the captures alone:
  the packet helper writes a NOP with the capture's id where the draw packet was, and the renderer
  draws it there (`onEngineDraw`). The first draws with no PS4 draw packet. On with Native
  Renderer; `LPN_ENGINE_SHADOWS=0` turns it off. The game's state commit still runs; the
  alpha-tested class (sites 0xa51b79, 0xa51d37) needs the materials' textures and is next.

### Stage 2 (skipping the engine's per-caster state work: measured, dropped)

- Codex's reading of 0xe61ae0, 0xeabdb0 and 0xe574c0: not pure deferred emission. 0xeabdb0 issues
  synchronization when ctx+0x32c bit 2 is set and prepares shaders (0xeba8c0); 0xe61ae0 emits the
  cull state itself. The native draws also still read depth, cull and viewport from the PM4 state.
- `LPN_ENGINE_TIMING=1` times the caster loop (0xa51d90), its commits (0xe61ae0 from 0xa51100) and
  its drawIndex calls. Fwha's run, busiest 10 s: loop 24.3 ms/s, commits 1.9 ms/s, drawIndex
  3.0 ms/s (327k casters). Skipping both would save under 0.1 ms a frame, so the commits stay.

### Stage 2 (the depth and normal prepass)

- There is no G-buffer: pass 9 is a depth and normal prepass (~2,700 draws) that SSAO and the
  material passes read. Its draws come from the engine's draw-command lists: list entries
  (0x36d0's command) call 0xea3f40, which sets the vertex and index buffers in the state block,
  commits (0xe61ae0) and tail-calls drawIndex (0xeac430), so their origin is 0x3700.
- `native/prepass.cpp`: vs_normal_rigid[_pt] with ps_normal[_pt] natively. The position is
  computed with the game's operations in its order, each rounded, as the translated shader does
  (the material passes depth-test against it), including the translator's clip z mapping. The
  pixel shader's half rounding before the export is kept too. Declined with an upscaler on (the
  scene is jittered and the camera read from these draws), positions in pixels or a polygon
  offset. 240 bytes of push constants.
- `LPN_NATIVE_COMPARE=prepass` (Fwha's runs): depth exact for both variants; the opaque variant's
  normals exact after the decode factor was corrected to the shader's 0x40008102 (255/127). The
  _pt variant's normals stay one 8-bit step off on a share of pixels, with the varyings, the
  encoding's rounding and the decode all as the game's: a known, invisible difference, not chased
  further.

### Stage 2 (the material pass, first pair)

- The forward material pass (~3,350 draws): two vertex shaders (`r_b1dst_a(vr)2d`, `r_b1dst`) cover
  ~2,500 draws across about ten pixel shader families, each full forward lighting (~850
  instructions, 13 textures).
- `native/material.cpp`: `r_b1dst_a(vr)2d` with `r_o1dst_m(vr)2ds` (~570 draws). Constants come from
  the shaders' own loads by their offsets, uploaded per draw (`Gpu::upload`). The position uses the
  prepass's operations. Codex's reading is in `docs/shaders/`.
- `LPN_NATIVE_COMPARE=material` (Fwha's run): ~57,000 draws compared, no pixel more than one 8-bit
  step off in either target, depth exact, none declined. Looked right in play.
- Three more pixel shaders of the family as variants of the same port (`r_o1dst_m(vr)2dst`,
  `r_o1dst_b(vr)2dst`, `r_o1dst_b(vr)2ds`: a detail normal map, and detail textures blended by
  their alpha), ~1,380 of the material pass's draws in all. Their names carry shader_names' " +1".
  Compare run: all four within one 8-bit step, depth exact.
- The `r_b1dst` family as `SIMPLE_MATERIAL` variants: `r_o1dst`, `r_o1dut` (specular map's green
  alone), `r_p1dut` (alpha-tested). The material pass now covers ~2,100 of its ~3,350 draws.
  Compare run: within one step, depth exact; once, a few thousand pixels of the edge mask (target 1)
  differed by up to 65/255, since that mask is a threshold that rounding can flip.

### Native draws at the old path's speed

Fwha measured ~45 fps with Native Renderer on against ~88 off at a busy town spot. With
`LPN_PROFILE` (now with a "native draws" line and native pass counts) and a perf profile:

- Native draws were recorded on the main recorder only, each draining the recorder threads: they
  now record in the threads' segments, engine-captured shadow casters too (`DrawCall::kEngine`).
- Native and translated draws on the same targets restarted the pass with a full barrier (~1,100
  passes a frame against ~115): they now share the open pass, a native draw counts only what it
  writes (a depth buffer it only tests is not written), and barriers follow the translated path's
  rules.
- One lock around every native draw: each pass now guards only its own state.
- Per draw, ~60 map lookups for the material's constants (now resolved once per shader pair) and
  two copied load maps in the analysis (now built once per cached program and shared).

Result: ~85–95 fps there with it on, GPU time ~10 ms against ~12 off.

### Reflective materials, and posters behind the walls

- The `[ref]` family: `r_o1dst[ref]`, `r_o1dut[ref]`, `r_o1du[ref]`, `r_p1dut[ref]`, with their
  environment cube map at its own binding and the `r_b1dst[ref]` / `r_b1dut[ref]` vertex shaders.
- Indoors, posters on the walls went black with Native Renderer on: they were drawn behind the
  walls. The simple and `[ref]` vertex shaders load the camera three times (for the position, for
  fog, for the reflection), each in its own branch, and the last listed load won. With vertex fog
  off, the fog branch's load is not taken and reads 0, so the camera sat at the origin. A load that
  reads 0 no longer replaces a value another load of the same draw set (the raster-to-uv scale of
  the pixel shaders has the same pattern, in the edge mask's branch).
- Compare mode now logs, per role (each on its own line, not roles past 6 together) and target,
  the first pixel differing by 8/255 or more: both values and the draw's constants, state and
  vertex layout. In compare mode the material pass also checks its cached load offsets.
- Native draws bind the index buffer as the translated draw does (from the buffer's start, with
  the first index in the draw), so both read the same copy of it.

### Characters: skin and the plain character material

- `native/character.cpp`, a pass of its own: characters light differently from the stage
  (ambient polynomial, Fresnel lobes, skin ramps, an extra lobe, material occlusion and grading).
  `s_b1dzt[skin]` + `sm_o1dzt[skin]` and `s_b1dst` + `sm_o1dzt` (~110 draws a frame). Both
  vertex shaders skin four bones from the palette in their own operation order, and move
  vertices by the deformation planes. Draws with more than one plane are declined, because the
  analysis keeps only one entry's loads. Codex's reading is in `docs/shaders/sm_o1dzt[skin].md`,
  and Codex drafted the port from it.
- Compare run (`LPN_NATIVE_COMPARE=character`), ~25,000 draws: colour within 1/255 and depth
  exact. A few thousand pixels of the edge mask (target 1) differ by up to ~115/255: as with the
  stage, it is a threshold and a sampled-offset test that rounding can move. Draws of
  `sm_o1dzt` with other vertex shaders (~4%) are still left to the translated path.

### Characters: hair

- The character pass draws hair: `s_b1dt[hair]` with `sm_b1ht[hair][offset][dedit]` and
  `sm_b1dzt[hair][cmask]` (~100 draws a frame). Two anisotropic lookup lobes take the place of
  the reflected-vector specular. The hair vertex shader has its own constant bindings and passes
  the specular shift as interpolants. The alpha test is done with demote.
- Every hair draw blends or marks stencil. Native draws now carry their targets' blend state and
  blend constants, as the renderer converts them for the translated pipeline
  (`native::Draw::blendState`, `blendConstants`). The character pass draws with those, and with the
  translated draw's stencil state.
- Compare run: `sm_b1ht` within 1/255. `sm_b1dzt[hair][cmask]` is within 4/255 on a few thousand
  pixels of a frame's blended layers.

### Alpha-tested characters, the reflective two-uv blend

- Character pass: `sm_p1dzt` (~38 draws a frame), which is `sm_o1dzt` with an alpha test. The
  test inserts 0x1c bytes at 0x11b0, so later PCs shift, and two loads next to it are reordered.
- Material pass: `r_o1dut_a(vr)2d[ref]` with `r_o1dut_m(vr)2d[ref]` (~70 draws a frame, role 15).
  It keeps the primary normal, uses specular green and its red for the reflection, and applies the
  detail texture to the diffuse only (`DIFFUSE_DETAIL_ONLY`, in the shader's own operation order).
  Codex drafted it against `r_o1dst_m(vr)2ds` and `r_o1dut[ref]`.
- Compare runs: both within 1/255, depth exact.

### Alpha-tested hair, reflective characters, eyes, a plain stage material

- Character pass, roles 6 to 8:
  - `sm_p1dzt[hair][cmask]`
  - `s_o1dzt[ref]` (an environment cube, sampled at (-x, y, z))
  - `s_o1dzt[eye][aref]` (its own skinning vertex shader with the eye's view terms)

  The cmask hair also multiplies its squared base colour by PSV[0x30] 0x110. Role 4 was missing
  that too, which made hair ~12% too bright where the tint was 0.78.
- Material pass, role 16: `r_b1d` with `r_o1d[ag]`, a material with no normal map or specular.
- Compare mode: each role now has its own draw budget, 8 a frame, so roles drawn late in the
  frame are compared too. There is room for 24 roles.
- Compare runs:
  - Eyes are exact.
  - Hair is within 2/255.
  - Role 16 is within 1/255.
  - `s_o1dzt[ref]` and the material role 15 are within 1/255, except on a few bright
    reflection pixels: up to ~40/255 and ~12/255, from the cube's sampling.
- Codex drafted these. Its full-file drafts are merged keeping the existing code. One draft
  rewrote a verified table, wrongly, and was caught by checking that the older variants'
  preprocessed GLSL is unchanged.

### Seven more scene shaders; the stage material blends

- Census (`lpn-captures/capture-5/passmap-7997.txt`, the rt1 passes): before this stage, native
  passes drew 2,947 of a town frame's 3,354 material draws.
- Material roles 17 to 22:
  - `r_b1dst`'s own pixel shader
  - `r_o1dst_b(vr)2dst[nte]`
  - `r_o1dut_b(vr)2dut[ref]`
  - `r_o1dut_m(vr)2du[ref]`
  - `r_o1d`
  - `r_o1dut_a(vr)2d`
- Character role 9: `sm_p1ht[hair][offset][dedit]`.
- The material pass blends and uses stencil as the translated pipeline does, as the character
  pass already did.
- Two pixel shaders read a register after a later fetch had replaced its contents, and the port
  had kept the older value:
  - `r_o1dst[ref]` (role 11): 0x870 loads the specular texture's alpha over the point light's red.
    The reflection is weighted by that alpha and multiplied by the specular colour. With no point
    lights, the port had drawn no reflection at all, up to 138/255 off.
  - `r_o1dut_a(vr)2d` (role 22): 0x818 loads the detail alpha over the indirect light. The
    added term is detail alpha times the squared detail.
- `r_o1dut_b(vr)2dut[ref]` (role 19) is still darker than the game, up to ~60/255. It is drawn only
  in compare mode until it matches.
- Compare runs: every other role within 1 to 5/255, except for a few cube-reflection highlight
  pixels (roles 15 and 20) and the usual edge-mask thresholds in target 1.

### Particles

- `native/particle.cpp`, a pass of its own: `ps_ptc_xxx` with the five billboard vertex shaders
  (`vs_ptc_bill_xx_xx_x_x_x_x`, `_x_n`, `_f_x_x_x`, `_f_x_x_n`, `xx_lv_x_x_x_n`), ~86 of a fight
  frame's 95 particle draws. Codex drafted it from the disassembly.
- What the particle draws needed from the framework:
  - instanced draws (fetch slots that the fetch shader indexes by v1-v3 read the instance, as the
    translator sets those registers)
  - every primitive type the translated pipeline draws, with rectangle and quad lists completed
    by the same geometry shaders the translated pipeline uses (`Gpu::Stage::Geometry`)
  - the vertex shader's sampled images (`native::Draw::vsTextures`), for the texture-driven
    animation (flags 0x20/0x40/0x80/0x200, `image_sample_lz`) and the atlas path (0x100)
- Compare run in a fight (`LPN_NATIVE_COMPARE=particle`): ~5,100 draws, within 1/255, depth exact.
  Particles drawn by other vertex shaders (`vs_ptc_bill_mn_*`, `mf_*`) are still translated.
- Open: compare mode froze once during a heat action (twice tried; a normal run there is fine).

### Engine-driven prepass

- The list prepass draws (`vs_normal_rigid` with `ps_normal` / `ps_normal_pt`, return 0x3700 from
  `eac430`) are captured in the engine's `drawIndex`: the fetch program's vertex inputs, the
  constants the native prepass loads, `_pt`'s textures and alpha reference, and the index range.
  `sceGnmDrawIndex` then writes a NOP `{kEnginePrepassTag, id, count, address}` in place of the
  draw, and the renderer builds the `native::Draw` from the capture without the GPU registers.
- `LPN_ENGINE_PREPASS_CHECK=1` keeps the game's draws and compares each capture against the draw
  the translated analysis builds: 1.34M draws, 0 differ. With the fixed reader ~86% of the list
  prepass draws are captured; the rest (a constant read the capture can't follow) stay translated.
- On by default with the Native Renderer; `LPN_ENGINE_PREPASS=0` turns it off. Fwha's run: no
  glitches, fps as before.
- The engine docs it rests on: `docs/engine/draw-command-lists.md`, `draw-state.md`, `user-data.md`.

### Engine feed (material and character draws)

- `LPN_ENGINE_FEED=1` (off by default): list draws whose pixel shader the material or character
  pass claims are analysed from the engine's user data instead of the registers'. Each stage's
  SGPRs as `decodeStage` reconstructs them, the fetch shader as `drawIndex` installs it (G+0x108,
  read after the call: the fetch metadata's own pointer is another for ~1.6% of draws), and each
  table as `drawIndex` copied it from the staging area (read after the call too: the dwords the
  reconstruction doesn't place are whatever staging held). The pointers go to content-addressed
  copies at `kFeedBase` (0x7F0000000000), which `readGuest` and the analysis' page cache serve.
- `LPN_ENGINE_SCENE_CHECK=1` with it checks the engine's SGPRs and whole tables against the
  registers (0 differ); `LPN_ENGINE_FEED_CHECK=1` analyses each fed draw both ways and compares
  data, buffers, images and fetch slots (9M stages, 7 differ: pixel-shader constants).
- Bugs on the way: the fetch shader pointer above, stale table dwords, and (found by Codex) copies
  reused by their contents from a slot the ring was about to overwrite.
- Fwha's run: no glitches; fps slightly lower than without it, hence off by default for now. The
  draws still come from the PM4 stream; the registers still give targets and fixed-function state.
- The engine prepass now keeps the game's draw when the registers rule the native prepass out
  (one scene lost ~65 draws to "not one colour target with depth").
- 2026-11-25: LPN_PROFILE showed the feed costing ~550 ms/s on the analysis thread (copying and
  hashing every table) and ~170 ms/s on the game's threads. The tables are now served from the
  captures themselves (addresses carry the capture's ring slot and generation) and each capture
  has one fault guard: the analysis thread's share fell to ~30 ms/s and fps matched a run without
  it (~84 against ~83 in the same spot). On by default since; `LPN_ENGINE_FEED=0` turns it off.
  The game threads' ~3 us a draw is probably mostly the engine state's cache misses (not measured), which the engine's
  own drawIndex then finds warm.
- 2026-11-25: the fed draws are made from their captures: a NOP {kEngineFeedDrawTag, id, count,
  index address} replaces the game's draw packet (its arguments only for a capture that's gone),
  and the command processor draws the capture's count and index address (eac430's arithmetic).
  Fwha's run: 8.4M draws made from captures, 0 disagreeing with the game's own arguments. Targets
  and fixed-function state still come from the registers.

### Engine materials: Stage 5, step 2

- LPN_ENGINE_MATERIAL_CHECK=1 retains ordinary feed/analysis/recording and compares a direct
  record for r_b1dst_a(vr)2d / r_o1dst_m(vr)2ds (material role 1). No candidate is recorded.
  CHECK wins if both switches are set. The existing feed must be enabled.
- LPN_ENGINE_MATERIAL=1 (default off) uses that record. Other variants and preflight declines
  follow the ordinary feed path. PM4 decides once per queued NOP and pins accepted captures.
  Upscaling, native compare, engine checks, tracing/timing, pass-map capture and shader debugging
  retain the ordinary route. Existing engine prepass/shadow paths are unchanged.
- drawIndex captures source identities and staging tables. The analysis walk completes a
  recycled flat record at the NOP, using its own PageCache over the analyser's ordered overlays.
  It publishes that record through the ordinary analysis FIFO; no material draw barrier or
  worker shader replay is needed. The recorder consumes exactly one FIFO entry per NOP.
  Records use the feed's installed fetch pointer and whole
  staging tables. Constants use the role's exact load-PC recipes, including zero values in
  scalar-controlled untaken blocks. Tables are already in ordinaryResourceFormat. A successful
  draw uses no scalar replay, translated modules or translated prefetch. GLSL is unchanged.
- Targets/fixed state, resource resolution, write/dependency tracking, retries and recorder
  segments stay in the shared renderer. Late resource/pass declines perform a private fresh
  analysis with pinned feed tables and the original shader/register snapshot. Analysis storage
  follows the same FIFO entry and normal deferred-upload recycling. External scalar reads in
  a late fallback use the record snapshot; decode declines get ordinary ordered worker analysis.
- Every 10 seconds of eligible draws, the engine material check line reports cumulative same
  and differ counts, and the first difference since the previous report. The first 20 differing
  draws print fields and analysed/direct values. Decoder failure, capture loss and load-map
  warmup count as fallbacks, separately from real field differences. Capture constants changed
  counts early records whose values differ from a second recipe decode through the analysis
  walker's ordered memory view. CHECK compares that same direct record against full analysis;
  successful direct draws skip full analysis. Constant-buffer contents are not
  snapshotted by the feed's descriptor tables: PM4 writes/DMA overlays must be observed.
  Raw descriptors are checked before candidate resource resolution,
  so a mismatch cannot upload unrelated candidate resources into the reference caches.
- Alongside native draws, LPN_PROFILE reports engine material draws direct, build milliseconds
  (recorder build only, summed across threads; candidate build only in CHECK), ordered-decode
  milliseconds on the walker, and fallbacks by reason,
  all per frame. Capture/other variant includes fed draws outside this pair. Policy/state decline
  before skipping analysis; resources/pass/ring use the private late fallback.
- Capture census across 6/7/8: 16/195/534 selected-PS draws (745 total), the largest material
  variant across these files. Their traces have no origin annotations, so this is an all-draw
  census; runtime eligibility remains restricted to the feed's list draws.
- Offline verification: the direct decoder matched gcn::analyze on the archived pair for 768
  combinations of vertex, pixel and mask flags (load values, descriptors and image inputs).
  This does not replace a game run with CHECK.

### Engine fixed state

- Codex's reading, `docs/engine/fixed-state.md`: where the engine keeps a list draw's colour and
  depth targets, blending and masks, depth/stencil, raster and polygon offset, viewport and
  scissor and primitive type, partly in the execution context `C` passed to the state commit
  `0xe61ae0` (now hooked to record it), partly in `S` and the committed blend/raster objects.
- `LPN_ENGINE_FIXED_CHECK=1` compares each known word with the draw's registers: 7.6M draws, every
  register 0 differ (words the engine doesn't hold, such as inactive targets' bases, stay unknown).
- The draws made from captures now take that state from the engine over the stream's registers
  (`applyFixed` in pm4.cpp; any word that changes is logged). Fwha's run: none changed.
- 2026-11-26: the rest of the registers the renderer reads for these draws (Codex's inventory,
  `docs/engine/remaining-registers.md`): the VS/PS stage registers from the selected shader
  headers (`G+0x100`, `G+0xc0`, +8) read after drawIndex, the pixel inputs from `G+0x240` for the
  emitted count, the screen scissor, VGT_SHADER_STAGES_EN (`S+0xd8`), colour CMASK/clear words and
  the pass defaults. The fixed check: 6.1M draws, 0 differ once PA_SC_MODE_CNTL_1 took the
  setter's constant bits (`0x06020000`, fa1eeb). Applied by default (`LPN_ENGINE_FIXED_SHADERS=0`
  off); Fwha's run: no register changed. Still from the stream: the window and generic scissors
  (no engine source found), and the renderer hashes the whole context to reuse analyses.

### Post-processing: the glow chain

- `native/post.cpp` (Codex's port from the disassembly, `~/lost-paradise-re/dis/post/`):
  ps_down_sample_2x4 and _4x4, ps_glow_pass0_lumi, ps_glow_pass1_ca (the eight blurs),
  ps_glow_pass2_5 (the combine), each with the game's vertex shader's outputs.
- Compare run (`LPN_NATIVE_COMPARE=post`): every role within 1/255, a handful of pixels a frame.
  The 4x4 downsample drawn with a depth target bound (half of them) stays translated.

### Post-processing: SSAO

- `native/post.cpp` roles 6-9 (Codex's port of the drawn programs, `~/lost-paradise-re/dis/ssao/`):
  the SSAO term (fx_ssao_test[dnrm]), its temporal filter, the four blurs (ps_ssao_blur) and the
  upsampling into the scene target with the depth buffer (ps_ssao_upsampling).
- Compare runs: the temporal filter, blurs and upsampling at 0 px in three runs (~200 draws each)
  once their arithmetic matched the translated shaders' (contraction, round-to-nearest export);
  drawn by default. The SSAO term still differs on ~0.1% of pixels by up to 100/255. A
  step-by-step check against the translated shader (math, sampling, quad handling) found no
  semantic mismatch. The differences are single occlusion samples tipping across a threshold from
  rounding, which the normal reconstruction amplifies. Fwha ran it on screen and saw nothing
  wrong, so it is drawn by default; LPN_POST_SSAO_DRAW=0 leaves it to the translated renderer.
- Safety, after a compare run flashed the screen white indoors: unmatched roles draw only into
  compare copies (native::Draw::compareCopy), and a flash guard (hle_videoout.cpp; on in compare
  mode or with LPN_FLASH_GUARD=1) logs and holds back frames whose brightness jumps (fades too).
  Two compare-mode rewrites (a depth+stencil copy, preparing the real draw first) made compare
  runs flash and were dropped; compare mode is as before but for compareCopy.

### Post-processing: hand-drawn outlines

- `native/post.cpp` roles 10-12 (Codex's port of the drawn programs, `~/lost-paradise-re/dis/outline/`):
  ps_hand_draw_2 (the outline term), fx_hand_draw_finalize (onto the scene with stencil and alpha
  blending) and ps_toon_edge_fxaa.
- Compare run: finalize and the edge FXAA at 0 px, the outline pass within 1/255 (about 4% of its
  pixels a step off); drawn by default.

### Post-processing: haze

- `native/post.cpp` role 13 (Codex's port, `~/lost-paradise-re/dis/haze/`): fx_haze_pass0 +3 with
  its two vertex shaders (screen rectangles, and p_dvtx_modulate meshes with their fetch formats
  decoded in the shader). Other vertex shaders, primitives, pixel positions, polygon offset and
  culling are left to the translated renderer.
- Compare run: 0 px on ~850 compared draws; drawn by default (LPN_POST_HAZE=0 leaves it to the
  translated renderer). A normal run with the flash guard was clean.
- Compare-mode fixes found on the way (the haze's first compare runs flickered glows and outlines
  on screen, though the haze itself matched):
  - The compared draws are chosen before they are routed (compareChoose in onDraw): only those are
    recorded on the main recorder; every claimed draw used to be, draining the recorder threads'
    segments thousands of times a frame.
  - A compare copy is kept for each target index, format and size. Replacing it when the size
    changed (the haze draws to three sizes) created images many times a frame, each moving
    imageGen_; that was what flickered (found with LPN_COMPARE_STOP=1/2/3, which stops a compared
    draw after routing, building or copying). Frequent imageGen_ moves disturbing translated
    rendering is worth a look if such flicker ever shows outside compare mode.

### Post-processing: screen-space shadows

- `native/post.cpp` role 14 (Codex's port, `~/lost-paradise-re/dis/shadow/`): fx_depth_to_shadow_cas3_char1
  with fx_depth_to_shadow +50, one full-screen draw a frame. It reads the scene depth and takes 16
  depth-compare samples (four-tap PCF on each of the three cascades and the character shadow map),
  blends the cascades by depth and writes the shadow term and a distance fade.
- Compare runs: within 1/255 on ~0.7% of pixels, never more. That held after the GLSL mirrored the
  translated arithmetic operation by operation, so the last step's cause is still open. Drawn by
  default (the outline pass's standard); LPN_POST_SHADOW=0 leaves it to the translated renderer.
  A normal run with the flash guard was clean.

### Long tail: the skinned character prepass

- `native/prepass.cpp` roles 3-4 (Codex's port, `~/lost-paradise-re/dis/prepass-skin/`): vs_normal_skin_n
  with ps_normal_mask_n (opaque skin) and vs_normal_skin_n_pt with ps_normal_mask_n_hair_pt (alpha-tested
  hair). Each fetch slot is bound on its own; any depth state and target size.
- Compare: the opaque role matched across ~20,000 draws (depth exact, ~40 px at 1/255) and is drawn by
  default (LPN_PREPASS_SKIN=0 leaves it to the translated renderer); a normal run was clean. The hair's
  depth matches but its normals differ on many pixels (up to 175/255); an op-by-op check of the
  normal math and constants found nothing, and the remaining candidate is the translated renderer's
  export routing and input defaults (D[20..22]). Compare copies only.

### Long tail: character shadow receivers and skinned alpha-tested depth

- `native/prepass.cpp` roles 5-7 (Codex's port, `~/lost-paradise-re/dis/longtail2/`):
  - Roles 5-6, the character shadow receivers: vs_sdw_cas3_normal[_pt] / vs_sdw_cas3_skin_pt with
    ps_sdw_cas3_char1[_pt]. Characters are drawn mesh by mesh into the screen-space shadow target,
    with three-cascade plus character-map PCF; the _pt variants alpha-test.
  - Role 7, skinned alpha-tested depth: lin_depth_skin_pt +1 with ps_depth_pt. Depth only, with no
    colour attachment.
- The first compare run turned every draw down: the port expected a 2560x1472 depth buffer, and the
  scene's is 2560x1536.
- Compare after that fix: role 5 at 0 px (~340 draws), role 6 within 1/255, role 7 at 0 px (~15,000
  draws). Drawn by default; LPN_PREPASS_LONGTAIL=0 leaves them to the translated renderer.
  A normal run was clean.

### Long tail: three more stage materials

- `native/material.cpp` roles 23-25 (Codex's ports, `~/lost-paradise-re/dis/longtail3/`):
  - r_o1d2u[ref]: geometric normal, two UV sets.
  - r_p1dst[tree][plant]: wind buffer, late alpha rejection.
  - r_o1d2u3t_m4d[nref][sign]: nine fetch slots, a 3D texture.
- A per-variant `unmatched` flag replaces kUnmatchedRole. r_o1dut_b(vr)2dut[ref] is still unmatched,
  though its last run was closer: mostly 0 px, at most 23/255.
- Compare: role 23 within 1/255 (~560 draws), role 24 at 0 px (84 draws), role 25 within 1/255
  (~1,500 draws). All three are drawn by default, and a normal run was clean.
- Compare mode now has 48 role slots. With 24, the material pass's role 24 was counted as role 23.
- Codex ports more reliably one variant per request; a three-variant request came back with stubs.

### Long tail: the plain character material

- `native/character.cpp` role 10 (Codex's port, `~/lost-paradise-re/dis/longtail4/`): s_o1dzt.fxo with s_b1dst +43
  (the body) and s_o1dzt[mouth] +2 (with its shifted loads). It has a per-variant unmatched flag.
- Compare: 0 px over ~6,500 draws. Drawn by default, and a normal run was clean.

### Long tail: the tree prepass

- `native/prepass.cpp` role 8 (Codex's port, `~/lost-paradise-re/dis/longtail5/`): lin_depth_rigid_tree_pt +1 with
  ps_normal_tree_pt. It has a wind buffer and an alpha test.
- The first run turned every draw down. The position's W came as DST_SEL 1 (the constant 1), and the check only
  allowed 7. The fetch-format decline now names the slot, format and selects, so a guess like that shows up in one run.
- Compare: 0 px over ~900 draws. Drawn by default with the other long-tail roles (LPN_PREPASS_LONGTAIL=0 turns
  them off). A normal run was clean.

### Post-processing: the star glare

- `native/post.cpp` role 15 (Codex's port, `~/lost-paradise-re/dis/glare/`): fx_star_glare. It is a full-screen
  rect filter drawn 18 times a frame into small targets (the streak directions and passes).
- Compare: 0 px over 30 draws (glare only shows near bright lights). Drawn by default, and LPN_POST_GLARE=0 leaves
  it to the translated renderer. A normal run was clean.

### Long tail: r_a1x and r_p1d[ag][tree][plant]

- Material roles 26-27 (Codex's ports, `~/lost-paradise-re/dis/longtail6/`).
- Compare: r_a1x at most 2/255 over ~7,300 draws (mostly 1/255); the plant variant within 1/255 over ~170 draws.
- Both are drawn by default, and a normal run was clean.

### The hair prepass, matched

- The skinned hair role (prepass role 4) now matches: within 1/255 over ~12,500 draws. It is drawn by default with
  the skin role (LPN_PREPASS_SKIN=0 turns both off), and a normal run was clean.
- The cause: the port computed the normal map's derivatives itself (textureGrad), unconditionally, and before the
  alpha discard. The translated program samples with implicit LOD, inside the alpha-test survivors' branch, and
  discards afterwards. That changed the chosen mip on hair edges.
- Ruled out first: SPI_PS_INPUT_CNTL routing. It is now exposed to native passes as Draw::psInputCntl, and every
  hair draw seen uses the identity; the hair role declines any other routing.

### The reflective material r_o1dut_b(vr)2dut[ref], matched

- Material role 19 had been compare-only since its port (up to ~60/255 darker). The cause: on some draws, image 0
  (the detail normal, sampled at 0x74) is a CUBE. The translated shader samples it with cubeDir(s, t, face), and the
  native pass bound it as a 2D sampler.
- Draws whose image 0 is not 2D (T# word 3 type != 9) are now declined, roughly a third of them. The rest match
  within 1/255 over ~2,800 draws, and the role is drawn by default. A normal run was clean.
- The texture-read order (the hair's problem) was checked too and is the same as the game's here.

### Long tail: blob shadows, two hair variants, two-texture skin

- Post role 16, `fx_simple_shadow` (the blob shadows under people and small objects): a decal box
  drawn as a triangle strip with one side culled, so the pipeline takes the draw's cull mode.
  Compare: within 1/255 on a few pixels (~1,500 draws). `LPN_POST_SIMPLE_SHADOW=0` turns it off.
- Character role 11, `sm_b1dzt[hair] +2` (the cmask hair shader without the tint, AO from the
  control map's blue): within 6/255 on a few hundred pixels (~650 draws).
- Character role 12, `sm_p1ht[ha][of][dedit][cm]` (the offset hair shader with the cmask tint):
  1 pixel at 1/255 (~160 draws).
- Character role 13, `sm_o1dztt[skin] +1` with `s_o1dztt[skin] +4` (a second normal map blended
  in, eight vertex material values): colour within 1/255, edge-mask target 1-5 px per 10 s.
- The translated pixel shaders carry no `precise` (the driver may fuse multiply-adds) and export
  through `packHalf2x16`. The character pass's helpers were `precise` with a round-to-zero export,
  which flipped threshold tests in the edge mask. Roles 1, 2 and 13 now follow the translated
  policy: role 2's mask target went from ~26,000 differing px per 10 s to ~40.
  `LPN_CHARACTER_CONTRACT=0` puts roles 1 and 2 back as they were.
- Suffixed names (`... +2`) in the character variants match exactly.

### Long tail: AA copy, five stage materials, distortion particles

- Post role 17, `ps_aa_filter_copy +5` (a full-screen copy in the glow and glare chain, with
  the shared rect VS): 0 px (~4,300 draws). `LPN_POST_AA_COPY=0` turns it off.
- Material roles 28-32, the `r_b1d +17` family: `r_p1du`, `r_b1ds`, `r_o1du +1`, `r_p1d[ag]`,
  `r_p1d`, each within 1/255. Their alpha tests `demote` rather than `discard`, so the mask
  samples after them keep defined derivatives; a compare run that had them `discard` lost the
  device once.
- `LPN_MATERIAL_OFF=29,31` leaves listed material roles to the translated renderer (bisecting).
- Particle role 2, `ps_ptc_rbf` with `vs_ptc_bill_mn_xx_x_x_k_x +5` / `_k_n +6` (a distortion
  effect): compare copies only. It shows up in few effects and was never compared in play.
  `LPN_PARTICLE_RBF=0` turns it off.

### Long tail: sky, r_b1dut, two eye shaders

- Material roles 33 `r_o1x +1` and 34 `r_o1x_a(vr)2d[sky]` (the sky; small shaders with their
  own VS entries and GLSL) and 35 `r_b1dut`: 0 px.
- Character roles 14 `s_o1d[eye][aref]` (0 px) and 15 `s_a1[ref][eye]` (an alpha-blended eye
  with a cube reflection; within 1/255). Role 15's source edits first landed in the HAIR arm,
  whose text has the same anchors, leaving its target-1 alpha wrong by up to 184/255.

### Long tail: shadow-map blur, dither

- Post role 18 `ps_shadowmap_blur` (seven samples of the character shadow target): 0 px.
  `LPN_POST_SHADOWMAP_BLUR=0` turns it off.
- Post role 19 `ps_diffuse_dither_a_4x4` with an unnamed VS, matched by its code
  (`Draw::vsCodeMatches`): within 1/255. Draws with another blend or strip shape stay translated.
  `LPN_POST_DITHER=0` turns it off.

### Long tail: gore shadow receiver, edge flash, r_o1dut_m(vr)2du

- Prepass role 9, `csdw_cas3_c2_skin[gore][pt] +1` with `csdw_cas0_c5_skin[pt] +3` (a skinned,
  alpha-tested cascade shadow receiver): within 1/255 (~5,400 draws). `LPN_PREPASS_CSDW=0` off.
- Character role 16, `ps_hflash_edge_ex` (the heat-action edge flash) with `vs_hflash_edge_ex`
  and its gore, gore+wrinkle, cloth and cloth+gore VS (the last four taken from the shader
  archive, `lpn-par extract`), any blend state and vertex layout: 0 px / within 1/255
  (~14,000 draws). `LPN_CHARACTER_HFLASH=0` off.
- Material role 36 `r_o1dut_m(vr)2du`: within 1/255 (~3,300 draws).
