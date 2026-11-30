// Calibrate and replay recorded lots with the same detector as the ESP.
#include "detector.hpp"
#include <iostream>
#include <map>
#include <optional>

int main() {
  try {
    cut::Json input;
    std::cin >> input;
    const double tolerance = input.at("tolerance_s");
    const double coverage = input.at("coverage_min");
    const double within = input.at("within_min");
    std::map<std::string, std::vector<cut::Sample>> recordings;
    std::map<std::string, std::vector<cut::Trial>> campaigns;
    for (const auto &lot : input.at("lots")) {
      const std::string id = lot.at("id");
      const double cutTime = lot.at("cut_s");
      auto &samples = recordings[id];
      cut::Detector features({cut::Ridge, 1, 0, 0});
      std::optional<double> signature;
      for (const auto &row : lot.at("samples")) {
        const auto [t, r, g, b] = row.get<std::array<double, 4>>();
        samples.push_back({t, r, g, b});
        if (!signature && t < cutTime) {
          features.sample(samples.back());
          if (t >= 240 && features.count >= 3)
            signature = features.smooth;
        }
      }
      if (!signature || samples.back().t < cutTime)
        throw std::runtime_error(id + ": prefixo ou cobertura insuficiente");
      campaigns[lot.at("campaign")].push_back(
          {id, cutTime, samples.back().t, *signature});
    }
    const cut::Loader load = [&](const std::string &id, const auto &consume) {
      for (const auto &sample : recordings.at(id))
        consume(sample);
    };
    cut::Json report = {{"tolerance_s", tolerance},
                        {"coverage_min", coverage},
                        {"within_min", within}};
    for (const auto &[name, lots] : campaigns) {
      report["by_campaign"][name] = cut::calibrate(
          lots, load, tolerance, [](const auto &) { return -1; }, coverage,
          within);
    }
    for (const auto &[source, training] : campaigns) {
      const auto model =
          report["by_campaign"][source]["model"].get<cut::Model>();
      for (const auto &[target, testing] : campaigns) {
        if (source == target)
          continue;
        cut::Score result;
        for (const auto &lot : testing)
          result.add(lot, cut::replay(lot, model, load), tolerance);
        report["transfer"][source + "_para_" + target] = result.report();
      }
    }
    std::cout << report.dump(2) << '\n';
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
