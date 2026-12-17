// Test driver for NemoTokenizer, used by tests/test_tokenizer.py.
//
//   tok_cli <tekken.json>  < records
//
// stdin : sequence of records, each = uint32 little-endian byte length + bytes.
// stdout: line 1: "vocab=N nspecial=N bos=N eos=N unk=N pad=N"
//         then one line per record, tab-separated:
//           ids (space-separated) \t hex(decode(ids)) \t det(1|0) \t encode(x, true)[0]
//         det = 1 iff encoding the record a second time gives identical ids.
// stderr: load time and throughput.
#include <chrono>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

#include "../src/tokenizer/nemo_tokenizer.hpp"

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s <tekken.json> < records\n", argv[0]);
        return 2;
    }
    using clk = std::chrono::steady_clock;
    auto t0 = clk::now();
    nemo::NemoTokenizer tok(argv[1]);
    double load_ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();

    std::string in((std::istreambuf_iterator<char>(std::cin)), std::istreambuf_iterator<char>());
    std::vector<std::string> recs;
    for (size_t i = 0; i + 4 <= in.size();) {
        uint32_t n = uint8_t(in[i]) | uint8_t(in[i + 1]) << 8 | uint8_t(in[i + 2]) << 16 | uint32_t(uint8_t(in[i + 3])) << 24;
        i += 4;
        if (i + n > in.size()) { std::fprintf(stderr, "truncated record\n"); return 2; }
        recs.emplace_back(in.substr(i, n));
        i += n;
    }

    std::printf("vocab=%u nspecial=%u bos=%u eos=%u unk=%u pad=%u\n", tok.vocab_size(), tok.num_special_tokens(),
                tok.bos_id(), tok.eos_id(), tok.unk_id(), tok.pad_id());

    static const char* hex = "0123456789abcdef";
    size_t total_bytes = 0, total_ids = 0;
    double enc_ms = 0;
    std::string line;
    for (const auto& r : recs) {
        auto t1 = clk::now();
        std::vector<uint32_t> ids = tok.encode(r);
        enc_ms += std::chrono::duration<double, std::milli>(clk::now() - t1).count();
        total_bytes += r.size();
        total_ids += ids.size();
        const bool det = tok.encode(r) == ids;
        const std::vector<uint32_t> with_bos = tok.encode(r, true);
        const std::string dec = tok.decode(ids);

        line.clear();
        for (size_t k = 0; k < ids.size(); ++k) {
            if (k) line += ' ';
            line += std::to_string(ids[k]);
        }
        line += '\t';
        for (unsigned char c : dec) { line += hex[c >> 4]; line += hex[c & 15]; }
        line += det ? "\t1\t" : "\t0\t";
        line += std::to_string(with_bos.empty() ? UINT32_MAX : with_bos[0]);
        line += '\n';
        std::fwrite(line.data(), 1, line.size(), stdout);
    }
    std::fprintf(stderr, "load %.0f ms; encoded %zu records, %zu bytes -> %zu ids in %.1f ms (%.1f MB/s)\n", load_ms,
                 recs.size(), total_bytes, total_ids, enc_ms, enc_ms > 0 ? total_bytes / enc_ms / 1e3 : 0.0);
    return 0;
}
