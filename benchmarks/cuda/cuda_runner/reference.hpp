// SPDX-License-Identifier: MIT OR Apache-2.0
// One checked launch. Each bN argument consumes N bytes from stdin and has
// separate guards. A uN argument passes N as a 32-bit scalar.
#pragma once
#include <charconv>
#include <cstdint>
#include <istream>
#include <stdexcept>
#include <string_view>
#include <vector>

struct Reference {
    static constexpr size_t guard = 256;
    static constexpr uint8_t sentinel = 0xa5;
    struct Arg {
        uint64_t value;
        size_t bytes;  // zero for scalar arguments
    };
    uint32_t grid[3], block[3], shared;
    std::vector<Arg> args;
    std::vector<uint8_t> arena;

    static uint32_t number(std::string_view text) {
        uint32_t value = 0;
        const auto end = text.data() + text.size();
        const auto result = std::from_chars(text.data(), end, value);
        if (result.ec != std::errc{} || result.ptr != end)
            throw std::runtime_error("invalid reference argument");
        return value;
    }

    Reference(int argc, const char *const *argv, std::istream &input) {
        if (argc < 12 || argc > 27)
            throw std::runtime_error("expected --reference PTX entry gx gy gz bx by bz shared args...");
        uint64_t threads = 1;
        for (int i = 0; i < 3; ++i) {
            grid[i] = number(argv[4+i]);
            block[i] = number(argv[7+i]);
            if (!grid[i] || grid[i] > 65535 || !block[i] || block[i] > 1024)
                throw std::runtime_error("invalid reference dimensions");
            threads *= block[i];
        }
        shared = number(argv[10]);
        if (threads > 1024 || shared > 49152)
            throw std::runtime_error("invalid reference resources");
        for (int i = 11; i < argc; ++i) {
            const std::string_view token(argv[i]);
            if (token.size() < 2) throw std::runtime_error("missing reference argument");
            const auto n = number(token.substr(1));
            if (token.front() == 'u') {
                args.push_back({n, 0});
                continue;
            }
            if (token.front() != 'b' || !n || n > (1u << 22))
                throw std::runtime_error("invalid reference buffer");
            const size_t offset = ((arena.size()+guard-1)/guard + 1)*guard;
            arena.resize(offset + n + guard, sentinel);
            input.read(reinterpret_cast<char *>(arena.data()+offset), n);
            if (!input) throw std::runtime_error("truncated reference buffer");
            args.push_back({offset, n});
        }
        if (arena.empty() || input.peek() != std::char_traits<char>::eof())
            throw std::runtime_error("invalid reference payload");
    }

    std::vector<uint8_t> unpack() const {
        std::vector<uint8_t> output;
        size_t cursor = 0;
        auto check_until = [&](size_t end) {
            while (cursor < end)
                if (arena[cursor++] != sentinel)
                    throw std::runtime_error("reference guard changed");
        };
        for (const auto &arg : args) {
            if (!arg.bytes) continue;
            check_until(arg.value);
            output.insert(output.end(), arena.begin()+cursor, arena.begin()+cursor+arg.bytes);
            cursor += arg.bytes;
        }
        check_until(arena.size());
        return output;
    }
};
