// SPDX-License-Identifier: MIT OR Apache-2.0
#include "reference.hpp"
#include <cassert>
#include <sstream>

static Reference example(const char *arg, const char *data) {
    const char *args[] = {"test", "--reference", "x.ptx", "kernel",
                          "2", "1", "1", "32", "1", "1", "2048",
                          "b3", arg, "b4"};
    std::istringstream input(data);
    return Reference(14, args, input);
}

template <typename F> static void rejects(F action) {
    try {
        action();
    } catch (const std::runtime_error &) {
        return;
    }
    throw std::runtime_error("invalid reference fixture accepted");
}

int main() {
    auto task = example("u42", "abcdefg");
    assert(task.grid[0] == 2 && task.block[0] == 32 && task.shared == 2048);
    assert(task.args[1].value == 42 && task.args[1].bytes == 0);
    const auto x = task.args[0].value, y = task.args[2].value;
    assert(x == 256 && y % 256 == 0 && y > x+3);
    task.arena[y] = 'D';
    const auto out = task.unpack();
    assert(std::string(out.begin(), out.end()) == "abcDefg");
    for (size_t pos : {x-1, x+3, y-1, y+4}) {
        task.arena[pos] = 0;
        rejects([&] { task.unpack(); });
        task.arena[pos] = Reference::sentinel;
    }
    rejects([] { example("u42", "abcdef"); });
    rejects([] { example("u42", "abcdefgh"); });
    rejects([] { example("b0", "abcdefg"); });
    rejects([] { example("u4294967296", "abcdefg"); });
    rejects([] { example("u3junk", "abcdefg"); });
}
