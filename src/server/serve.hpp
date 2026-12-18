// `nemo serve`: the local OpenAI-compatible API server + admin API (docs/design-gui-app.md
// §2, §5.1, §5.3, §5.4; P1). Entry point called by src/main.cpp for argv[1] == "serve".
#pragma once

namespace nemo {
namespace server {

int serve_main(int argc, char** argv);

}  // namespace server
}  // namespace nemo
