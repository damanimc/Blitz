#pragma once

#include <cwctype>
#include <filesystem>

namespace blitz {
inline bool natural_less(const std::filesystem::path& a, const std::filesystem::path& b) {
    const auto x = a.filename().wstring(), y = b.filename().wstring();
    std::size_t i = 0, j = 0;
    while (i < x.size() && j < y.size()) {
        if (x[i] >= L'0' && x[i] <= L'9' && y[j] >= L'0' && y[j] <= L'9') {
            const auto begin_i = i, begin_j = j;
            while (i < x.size() && x[i] == L'0') ++i;
            while (j < y.size() && y[j] == L'0') ++j;
            const auto digits_i = i, digits_j = j;
            while (i < x.size() && x[i] >= L'0' && x[i] <= L'9') ++i;
            while (j < y.size() && y[j] >= L'0' && y[j] <= L'9') ++j;
            if (i - digits_i != j - digits_j) return i - digits_i < j - digits_j;
            const auto cmp = x.compare(digits_i, i - digits_i, y, digits_j, j - digits_j);
            if (cmp != 0) return cmp < 0;
            if (i - begin_i != j - begin_j) return i - begin_i < j - begin_j;
        } else {
            const auto left = std::towlower(x[i]), right = std::towlower(y[j]);
            if (left != right) return left < right;
            ++i; ++j;
        }
    }
    if (i != x.size() || j != y.size()) return i == x.size();
    return x < y;
}

} // namespace blitz

