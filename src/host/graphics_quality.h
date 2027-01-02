// The launcher's quality settings that change the game itself (common/settings_file.h): SSAO
// and Shadow Quality. Both are set up once at boot, so a change takes effect at the next start.
#pragma once

#include <string>

namespace host {

class Module;

// Shadow Quality: the size of the game's eight shadow depth maps (the sun's cascades and the
// near and character maps, eRT_INDEX_DEPTH/COLOR_1024x1024_0S..7S in its render target table,
// 1024x1024 on PS4). The game fills that table in at boot (0x98cd60) and creates the maps from
// it. Off the game's own size (1024) this rewrites the sizes that code stores; returns false when the eboot does not
// hold the expected table (another game version), which leaves it as it is.
bool patchShadowMaps(Module& eboot, int size);

// Draw Distance (common/settings_file.h DrawDistance: 0 Near, 1 Original, 2 Far). A stage's map
// file (*.ari) lists, for each area, the other areas in up to five rings by distance. The game
// streams in full detail the areas of rings 0-2 around the one the player is in (0xa4c230:
// `cmp $2` on the ring 0xa4ce20 returns) and leaves the rest to the stage's low-detail models.
// Near keeps rings 0-1, Far takes all of them. Returns false on an unexpected eboot.
bool patchDrawDistance(Module& eboot, int choice);

// Issue #215: the game makes an area's model instance (0x4889c0) once its resource says it is
// loaded, and reads the resource's model without a check. This hook leaves the instance for a
// later frame when that model, or its data, is missing. Returns false on an unexpected eboot.
bool guardAreaModels(Module& eboot);

// Geometry Quality: the most passers-by ("wanderers") the game keeps out at once. Its wanderer
// manager makes a pool of 255 (127 off the main city) and caps those out each frame at
// +0x5484: 255, or 127 in battle or a reduced mode (0xcf98f4). This lowers both caps to `size`
// and half of it; the pool, and so the most there can be, stays the game's. Returns false on an
// unexpected eboot.
bool patchCrowdSize(Module& eboot, int size);

// LoD Scaling: passers-by update every frame within 15 m of the camera, every third frame out
// to 50 m and every fifth beyond (0xd207d6: squared distances 225 and 2500, four lanes each at
// 0x2008580 and 0x2008590, used nowhere else). This multiplies both distances by `scale`.
bool patchCrowdLod(Module& eboot, double scale);

// SSAO off: the host file to open for `path` (a game file). For the shader archive that holds
// the SSAO term (data/shader/sh_devil_ps4.par, fx_ssao_test*.fxo) it is a copy in
// lpn-data/graphics whose SSAO term programs, and its blur, upsampling and temporal filter, write
// "no occlusion" (1.0) instead: those passes then fetch nothing, and the materials draw unshaded
// by the term. Every other path, and SSAO on, is path itself.
std::string graphicsFile(const std::string& path);

} // namespace host
