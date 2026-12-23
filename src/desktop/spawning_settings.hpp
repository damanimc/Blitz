#pragma once
#include "../core/json.hpp"
#include <algorithm>
#include <filesystem>
#include <string>
#include <vector>

namespace blitz::desktop {
struct SpawningProjectSettings {
    std::string catalogue;
    int reserve{};
    bool sensitivity_pruning{};

    template<class Resolve> void load(const json::Value& training, Resolve resolve) {
        catalogue = resolve(training.find("timed_seed_catalogue") ? training.at("timed_seed_catalogue").as_string_or() : "");
        reserve = std::max(0, training.find("spawning_reserve") ? training.at("spawning_reserve").as_int_or(0) : 0);
        sensitivity_pruning = training.find("sensitivity_pruning") && training.at("sensitivity_pruning").as_bool_or(false);
    }
    template<class Relative> void save(json::Value& training, Relative relative) const {
        training["timed_seed_catalogue"] = relative(catalogue);
        training["spawning_reserve"] = reserve;
        training["sensitivity_pruning"] = sensitivity_pruning;
    }
    void append(std::vector<std::wstring>& args, bool enabled) const {
        if (enabled) {
            if (!catalogue.empty())
                args.insert(args.end(), {L"--timed-seed-catalogue", std::filesystem::u8path(catalogue).wstring()});
            args.insert(args.end(), {L"--spawning-reserve", std::to_wstring(reserve)});
        }
        // Pruning also applies when spawning is disabled.
        args.insert(args.end(), {L"--sensitivity-pruning", sensitivity_pruning ? L"1" : L"0"});
    }
};
}
