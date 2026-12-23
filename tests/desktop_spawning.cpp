#include "../src/desktop/spawning_settings.hpp"
#include <iostream>
#include <stdexcept>
void check(bool ok) { if (!ok) throw std::runtime_error("Spawning settings regression"); }
int main() {
    using namespace blitz;
    auto identity=[](const std::string& p){return p;};
    auto resolve=[](const std::string& p){return p.empty()?p:std::string("/projects/demo/")+p;};
    auto relative=[](const std::string& p){return p.substr(std::string("/projects/demo/").size());};
    desktop::SpawningProjectSettings settings;
    settings.load(json::parse(R"({"timed_seed_catalogue":"outputs/timed seeds","spawning_reserve":1000000,"sensitivity_pruning":true})"),resolve);
    json::Value saved;
    settings.save(saved,relative);
    desktop::SpawningProjectSettings loaded;
    loaded.load(json::parse(json::dumps(saved)),resolve);
    check(loaded.catalogue==settings.catalogue && loaded.reserve==1000000 && loaded.sensitivity_pruning);
    std::vector<std::wstring> args;
    loaded.append(args,true);
    check(args==std::vector<std::wstring>{L"--timed-seed-catalogue",L"/projects/demo/outputs/timed seeds",L"--spawning-reserve",L"1000000",L"--sensitivity-pruning",L"1"});
    args.clear(); loaded.append(args,false);
    check(args==std::vector<std::wstring>{L"--sensitivity-pruning",L"1"});
    loaded.load(json::parse("{}"),identity);
    check(loaded.catalogue.empty() && loaded.reserve==0 && !loaded.sensitivity_pruning);
    loaded.load(json::parse(R"({"spawning_reserve":-1})"),identity);
    check(loaded.reserve==0);
    std::cout<<"PASS: JSON round trip, relative paths with spaces, CLI flags, disabled spawning, legacy defaults, invalid reserve\n";
}
