#include "server/sse.hpp"

namespace nemo {
namespace server {

const char* const kSseDone = "data: [DONE]\n\n";

static void data_lines(std::string& o, std::string_view p) {
    for (;;) {
        const size_t nl = p.find('\n');
        o += "data: ";
        std::string_view line = p.substr(0, nl);
        if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
        o.append(line.data(), line.size());
        o += '\n';
        if (nl == std::string_view::npos) break;
        p.remove_prefix(nl + 1);
    }
    o += '\n';
}

std::string sse_data(std::string_view payload) {
    std::string o;
    o.reserve(payload.size() + 8);
    data_lines(o, payload);
    return o;
}

std::string sse_event(std::string_view event, std::string_view payload) {
    std::string o = "event: ";
    o.append(event.data(), event.size());
    o += '\n';
    data_lines(o, payload);
    return o;
}

std::string sse_comment(std::string_view text) {
    std::string o = ": ";
    for (char c : text) o += (c == '\n' || c == '\r') ? ' ' : c;
    o += "\n\n";
    return o;
}

}  // namespace server
}  // namespace nemo
