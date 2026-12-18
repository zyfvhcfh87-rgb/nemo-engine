// Server-sent events framing (text/event-stream). Frames are written inside an HTTP chunked
// response (http::chunk). Payloads are single-line JSON; a payload containing '\n' is split
// into several "data:" lines as the SSE spec requires.
#pragma once
#include <string>
#include <string_view>

namespace nemo {
namespace server {

std::string sse_data(std::string_view payload);                          // "data: <p>\n\n"
std::string sse_event(std::string_view event, std::string_view payload);  // "event: <e>\ndata: <p>\n\n"
std::string sse_comment(std::string_view text);                           // ": <text>\n\n" (keep-alive)
extern const char* const kSseDone;                                        // "data: [DONE]\n\n"

}  // namespace server
}  // namespace nemo
