#include "station.hpp"
#include <filesystem>
#include <iostream>
#include <unistd.h>
using namespace cut;
void check(bool v) {
  if (!v)
    throw std::runtime_error("test failed");
}
int main() {
  char seedDir[] = "/tmp/cut-seed-XXXXXX";
  check(mkdtemp(seedDir));
  {
    Station seeded(seedDir, "test", [] { return 10000000; });
    seeded.seedTestCut();
    auto status = seeded.handle({{"op", "status"}}, 0);
    auto lot = status["lots"]["testeCorte"];
    check(lot["synthetic"] == true);
    check(lot["count"] == 1801);
    check(lot["annotations"][0]["s"] == 1500);
    int readings = 0;
    seeded.handle({{"op", "read"}, {"lot", "testeCorte"}, {"from", 0}}, 0);
    std::ifstream series(std::string(seedDir) + "/testeCorte.bin",
                         std::ios::binary);
    Sample sample{};
    double previous = -1;
    while (series.read(reinterpret_cast<char *>(&sample), sizeof(sample))) {
      check(sample.t > previous && sample.r > 0 && sample.g > 0 &&
            sample.b > 0);
      previous = sample.t;
      ++readings;
    }
    check(readings == 1801);
  }
  std::filesystem::remove_all(seedDir);
  char dir[] = "/tmp/cut-test-XXXXXX";
  check(mkdtemp(dir));
  int request = 0;
  double now = 0;
  {
    Station s(dir, "test", [] { return 10000000; });
    auto cmd = [&](Json q) {
      q["request"] = std::to_string(++request);
      q["key"] = "test";
      auto res = s.handle(q, now);
      if (res["ok"] != true)
        throw std::runtime_error(res.dump());
      return res;
    };
    cmd({{"op", "recipe"},
         {"recipe", "Y"},
         {"temperature", 35},
         {"rennet", .04},
         {"tol", 20},
         {"coverage", 1},
         {"within", 1}});
    for (int i = 0; i < 22; ++i) {
      auto lot = cmd({{"op", "start"},
                      {"recipe", "Y"},
                      {"production", i == 21}})["running"];
      for (int j = 0; j <= 1800; ++j) {
        s.sample(now, 1, 1, 100 + j * .1);
        ++now;
      }
      cmd({{"op", "mark"}, {"lot", lot}, {"s", 300}});
      cmd({{"op", "stop"}, {"lot", lot}});
      if (i == 19) {
        cmd({{"op", "calibrate"}, {"recipe", "Y"}});
      }
      if (i == 20) {
        cmd({{"op", "release"}, {"recipe", "Y"}, {"version", 1}});
      }
    }
    check(cmd({{"op", "status"}})["lots"]["L22"]["alarm"] == 300);
    check(
        cmd({{"op", "read"}, {"lot", "L22"}, {"from", 1799}})["rows"].size() ==
        2);
    auto dup = Json{{"op", "start"}, {"recipe", "Y"}, {"request", "same"}};
    check(s.handle(dup, now) == s.handle(dup, now));
  }
  Station recovered(dir, "test", [] { return 10000000; });
  check(recovered.handle({{"op", "status"}}, 0)["lots"]["L23"]["state"] ==
        "interrupted");
  std::filesystem::remove_all(dir);
  std::cout << "OK\n";
}
