#pragma once
#include <cstdint>

namespace blitz {
inline constexpr std::uint32_t progressive_sh_flag = 1u << 9;
inline constexpr int checkpoint_sh_degree(std::uint32_t flags) {
    const auto encoded = (flags & ~progressive_sh_flag) >> 7;
    return encoded > 2 || ((flags & progressive_sh_flag) && (!(flags & 4) || encoded == 0))
        ? -1 : 1 + int(encoded);
}
}
