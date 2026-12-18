// P0 placeholder: `nemo serve` lands in the P1 commit.
#include <cstdio>

#include "server/serve.hpp"

namespace nemo {
namespace server {

int serve_main(int, char**) {
    std::fprintf(stderr, "nemo: serve: not built in this revision\n");
    std::printf("{\"status\":\"usage_error\",\"cmd\":\"serve\",\"exit_code\":2,\"error\":\"serve not built\"}\n");
    return 2;
}

}  // namespace server
}  // namespace nemo
