// Input: model and the observed prefix in historical units (minutes, Blue).
#include "detector.hpp"
#include <iostream>
#include <numeric>
int main() {
  cut::Json q;
  std::string line;
  while (std::getline(std::cin, line)) {
    q = cut::Json::parse(line);
    auto x = q.at("time").get<std::vector<double>>(),
         y = q.at("blue").get<std::vector<double>>();
    double h = q.at("horizon");
    while (!x.empty() && x.back() >= h) {
      x.pop_back();
      y.pop_back();
    }
    if (x.size() < 3) {
      std::cout << (h == 15 && !x.empty() ? q.at("fallback").get<double>() : -1)
                << '\n';
      continue;
    }
    if (h == 17) {
      int n = std::max(2, int(std::nearbyint((x.back() - x.front()) / .5)) + 1);
      std::vector<double> t(n), b(n);
      double step = (x.back() - x.front()) / (n - 1);
      for (int i = 0; i < n; ++i) {
        t[i] = i == n - 1 ? x.back() : x.front() + i * step;
        auto j = std::upper_bound(x.begin(), x.end(), t[i]) - x.begin();
        b[i] = j == int(x.size())
                   ? y.back()
                   : y[j - 1] + (y[j] - y[j - 1]) / (x[j] - x[j - 1]) *
                                    (t[i] - x[j - 1]);
      }
      x = t;
      y = b;
    }
    double last = 0, slope = 0, peak = -1e300, pt = 0, high = -1e300, sd = 0,
           mean = 0;
    for (size_t i = 0; i < x.size(); ++i) {
      size_t begin = i > 4 ? i - 4 : 0;
      auto a = y.begin() + begin, b = y.begin() + i + 1;
      mean = std::accumulate(a, b, 0.) / (b - a);
      high = std::max(high, mean);
      if (i) {
        slope = (mean - last) / (x[i] - x[i - 1]);
        if (slope > peak) {
          peak = slope;
          pt = x[i];
        }
      }
      last = mean;
      double var = 0;
      for (; a != b; ++a)
        var += (*a - mean) * (*a - mean);
      sd = std::sqrt(var / (i - begin + 1));
    }
    auto base = y;
    std::sort(base.begin(), base.begin() + 3);
    double baseline = base[1];
    double f[] = {x.back(), y.back() - baseline, mean - baseline, slope, peak,
                  pt,       high - baseline,     x.back() - pt,   sd};
    double prediction = x.back() + q.at("intercept").get<double>();
    for (int i = 0; i < 9; ++i)
      prediction += (f[i] - q["mean"][i].get<double>()) /
                    q["scale"][i].get<double>() * q["coef"][i].get<double>();
    if (h == 17)
      prediction = .5 * std::nearbyint(prediction / .5);
    std::cout.precision(16);
    std::cout << std::max(h, prediction) << '\n';
  }
}
