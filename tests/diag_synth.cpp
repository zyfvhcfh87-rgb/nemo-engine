// Writes a SYNTHETIC mini-model (native layout: dense.bin / experts.bin / manifest.json /
// params.json) plus a synthetic tekken.json into a directory, for the nemo CLI tests
// (tests/run_diag.sh). Never opens weights/** or ~/Downloads/**.
//
//   diag_synth cpu   DIR    orchestrator mini dims (tests/test_orchestrator.cpp; ~4.4 MB)
//   diag_synth metal DIR    metal-shaped dims (tests/test_metal_equiv.cpp conditioned; ~18 MB)
#include <sys/stat.h>

#include <cstdio>
#include <string>

#include "orch_synth.hpp"

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: diag_synth cpu|metal DIR\n");
        return 2;
    }
    const std::string kind = argv[1], dir = argv[2];
    synth::MiniDims d;
    if (kind == "metal") {
        d.gH = 2; d.gDK = 128; d.gDV = 16; d.gNH = 3; d.gK = 4;
        d.HQ = 16; d.HD = 256; d.HI = 4; d.DI = 128;
        d.topk = 64; d.out_gain = 0.01f; d.max_forget = 0.f;
    } else if (kind != "cpu") {
        std::fprintf(stderr, "diag_synth: kind must be cpu or metal\n");
        return 2;
    }
    mkdir(dir.c_str(), 0755);
    const size_t n = synth::write_synth_model(dir, d, kind == "metal" ? 4321 : 1234);
    synth::write_synth_tekken(dir + "/tekken.json");
    std::printf("diag_synth: %s model, %zu tensors -> %s\n", kind.c_str(), n, dir.c_str());
    return 0;
}
