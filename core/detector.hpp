#pragma once
#include "json.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>
namespace cut {
using Json = nlohmann::json;
struct Sample {
  double t, r, g, b;
};
enum Strategy { Clock, Level, Slope, Cusum, Ridge };
struct Model {
  int strategy = Clock;
  double gain = 1, target = 0, intercept = 0;
};
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(Model, strategy, gain, target, intercept)
struct Detector {
  Model model;
  double baseline = 0, smooth = 0, sum = 0, last = -1, forecast = -1,
         alarm = -1;
  int count = 0;
  explicit Detector(Model m) : model(m) {}
  void sample(Sample s) {
    if (s.t <= last || !std::isfinite(s.b) || s.b <= 0)
      return;
    if (!count)
      baseline = s.b;
    const double v = s.b / baseline - 1, dt = count ? s.t - last : 1;
    const double prior = smooth;
    smooth += (1 - std::exp(-dt / 5)) * (v - smooth);
    sum = std::max(0., sum + (std::abs(smooth) - 0.01) * std::min(dt, 2.));
    last = s.t;
    ++count;
    if (count < 3 || forecast >= 0)
      return;
    switch (model.strategy) {
    case Clock:
      forecast = model.target;
      break;
    case Ridge:
      if (s.t >= 240)
        forecast = std::max(s.t, model.intercept + model.target * smooth);
      break;
    case Level:
      if (std::abs(smooth) >= model.target)
        forecast = s.t;
      break;
    case Slope:
      if (std::abs(smooth - prior) / dt >= model.target)
        forecast = s.t;
      break;
    case Cusum:
      if (sum >= model.target)
        forecast = s.t;
      break;
    }
  }
  void tick(double t) {
    if (alarm < 0 && forecast >= 0 && t >= forecast)
      alarm = t;
  }
};
struct Trial {
  std::string id;
  double cut, end, feature;
};
using Loader = std::function<void(const std::string &,
                                  const std::function<void(Sample)> &)>;
inline Model fit(int strategy, double gain, const std::vector<Trial> &train) {
  std::vector<double> cuts;
  double mx = 0, my = 0;
  for (auto &v : train) {
    cuts.push_back(v.cut);
    mx += v.feature;
    my += v.cut;
  }
  std::sort(cuts.begin(), cuts.end());
  mx /= train.size();
  my /= train.size();
  Model m{strategy, gain,
          (cuts[cuts.size() / 2] + cuts[(cuts.size() - 1) / 2]) / 2, 0};
  if (strategy == Level)
    m.target = .02 * gain;
  if (strategy == Slope)
    m.target = .001 * gain;
  if (strategy == Cusum)
    m.target = 2 * gain;
  if (strategy == Ridge) {
    double cov = 0, var = 0;
    for (auto &v : train) {
      cov += (v.feature - mx) * (v.cut - my);
      var += std::pow(v.feature - mx, 2);
    }
    m.target = cov / (var + .001 * gain);
    m.intercept = my - m.target * mx;
  }
  return m;
}
struct Score {
  int n = 0, alarms = 0, hits = 0;
  double absolute = 0, worst = 0;
  Json rows = Json::array();
  void add(const Trial &v, double alarm, double tol) {
    ++n;
    Json row = {{"lot", v.id}, {"alarm_s", alarm}, {"cut_s", v.cut}};
    if (alarm >= 0) {
      double e = alarm - v.cut;
      ++alarms;
      hits += std::abs(e) <= tol;
      absolute += std::abs(e);
      worst = std::max(worst, std::abs(e));
      row["error_s"] = e;
      row["relative_pct"] = 100 * std::abs(e) / v.end;
    }
    rows.push_back(row);
  }
  double mae() const { return alarms ? absolute / alarms : 1e20; }
  Json report() const {
    return {{"lots", n},
            {"coverage", double(alarms) / n},
            {"within", double(hits) / n},
            {"mae_s", alarms ? Json(mae()) : Json(nullptr)},
            {"worst_s", alarms ? Json(worst) : Json(nullptr)},
            {"rows", rows}};
  }
};
inline double replay(const Trial &trial, Model m, const Loader &load) {
  Detector d(m);
  load(trial.id, [&](Sample s) {
    if (d.forecast >= 0 && d.forecast <= s.t)
      d.tick(d.forecast);
    d.sample(s);
    d.tick(s.t);
  });
  if (d.forecast >= 0 && d.forecast <= trial.end)
    d.tick(d.forecast);
  return d.alarm;
}
inline Model select(const std::vector<Trial> &data, const Loader &load,
                    double tol, int preferred, double coverage, double within) {
  Score best;
  Model winner;
  bool first = true, bestEligible = false;
  std::vector<int> order = {Clock, Level, Slope, Cusum, Ridge};
  if (preferred >= 0 && preferred <= Ridge)
    std::rotate(order.begin(), order.begin() + preferred,
                order.begin() + preferred + 1);
  for (int s : order)
    for (double gain : {.5, 1., 2.}) {
      if (s == Clock && gain != 1)
        continue;
      Score score;
      for (int fold = 0; fold < 3; ++fold) {
        std::vector<Trial> train;
        for (size_t i = 0; i < data.size(); ++i)
          if (int(i % 3) != fold)
            train.push_back(data[i]);
        Model m = fit(s, gain, train);
        for (size_t i = fold; i < data.size(); i += 3)
          score.add(data[i], replay(data[i], m, load), tol);
      }
      bool eligible =
          score.alarms >= coverage * score.n && score.hits >= within * score.n;
      if (first || eligible > bestEligible ||
          (eligible == bestEligible &&
           (score.hits > best.hits ||
            (score.hits == best.hits && score.mae() < best.mae())))) {
        first = false;
        bestEligible = eligible;
        best = score;
        winner = fit(s, gain, data);
      }
    }
  return winner;
}
inline Json
calibrate(std::vector<Trial> data, const Loader &load, double tol,
          const std::function<int(const std::vector<Trial> &)> &similar,
          double coverage, double within) {
  if (data.size() < 5)
    throw std::runtime_error(
        "São necessários cinco lotes independentes para validação agrupada.");
  Score outer;
  for (int fold = 0; fold < 5; ++fold) {
    std::vector<Trial> train;
    for (size_t i = 0; i < data.size(); ++i)
      if (int(i % 5) != fold)
        train.push_back(data[i]);
    auto m = select(train, load, tol, similar(train), coverage, within);
    for (size_t i = fold; i < data.size(); i += 5)
      outer.add(data[i], replay(data[i], m, load), tol);
  }
  return {{"model", select(data, load, tol, similar(data), coverage, within)},
          {"validation", outer.report()},
          {"tolerance_s", tol},
          {"eligible", outer.hits >= within * outer.n &&
                           outer.alarms >= coverage * outer.n}};
}
} // namespace cut
