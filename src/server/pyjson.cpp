#include "server/pyjson.hpp"

namespace nemo {
namespace server {

using json::Value;

bool py_canonical(std::string_view text, std::string* out) {
    Value v;
    // Python's json has no fixed depth limit (RecursionError around 1000 frames); 512 keeps
    // the parser bounded while accepting any realistic argument object.
    if (!json::parse_python(text, &v, nullptr, 512)) return false;
    *out = json::dump_python(v);
    return true;
}

std::string py_arguments(std::string_view text) {
    if (text.empty()) return "{}";
    std::string out;
    if (py_canonical(text, &out)) return out;
    return json::dump_python(Value(text));   // kept as a string, dumped as one
}

std::string py_arguments(const Value& v) {
    if (v.is_null()) return "{}";
    if (v.is_string()) return py_arguments(std::string_view(v.as_string()));
    return json::dump_python(v);
}

std::string py_tools_json(const std::vector<ToolDef>& tools) {
    if (tools.empty()) return "";
    Value list = Value::array();
    for (const ToolDef& t : tools) {
        Value fn = Value::object();
        fn.set("name", t.name);
        fn.set("description", t.description);
        fn.set("parameters", t.parameters.is_null() ? Value::object() : t.parameters);
        Value tool = Value::object();
        tool.set("type", "function");
        tool.set("function", std::move(fn));
        list.push(std::move(tool));
    }
    return json::dump_python(list);
}

}  // namespace server
}  // namespace nemo
