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

// SSAO off: the host file to open for `path` (a game file). For the shader archive that holds
// the SSAO term (data/shader/sh_devil_ps4.par, fx_ssao_test*.fxo) it is a copy in
// lpn-data/graphics whose SSAO term programs write "no occlusion" (1.0) instead, so the game's
// own blur and upsampling pass on a white term and its materials draw unshaded by it. Every
// other path, and SSAO on, is path itself.
std::string graphicsFile(const std::string& path);

} // namespace host
