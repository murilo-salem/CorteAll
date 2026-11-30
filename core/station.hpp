#pragma once
#include "detector.hpp"
#include <chrono>
#include <cstdio>
#include <fstream>
#include <limits>
#include <memory>
namespace cut {
class Station {
  std::string dir, key;
  Json db = {{"revision", 0},
             {"recipes", Json::object()},
             {"lots", Json::object()},
             {"requests", Json::object()}};
  std::string running;
  double origin = 0;
  int sensorPeriod = 1;
  std::unique_ptr<Detector> detector;
  struct CloseFile {
    void operator()(FILE *f) const { fclose(f); }
  };
  using File = std::unique_ptr<FILE, CloseFile>;
  File writer;
  bool storageFailed = false;
  std::function<size_t()> freeBytes;
  std::string path(const std::string &id) const {
    return dir + "/" + id + ".bin";
  }
  void persist() {
    int rev = db.at("revision").get<int>() + 1;
    db["revision"] = rev;
    std::ofstream out(dir + "/state" + std::to_string(rev % 2),
                      std::ios::trunc);
    out << db.dump();
    out.close();
    if (!out) {
      storageFailed = true;
      writer.reset();
      running.clear();
      throw std::runtime_error(
          "Falha ao gravar estado. Verifique a memória e reinicie a estação.");
    }
  }
  void loadSamples(const std::string &id,
                   const std::function<void(Sample)> &consume) const {
    File f(fopen(path(id).c_str(), "rb"));
    if (!f)
      throw std::runtime_error("Série ausente.");
    Sample s;
    while (fread(&s, sizeof s, 1, f.get()) == 1)
      consume(s);
    if (ferror(f.get()))
      throw std::runtime_error("Falha de leitura.");
  }
  static void require(bool condition, const char *msg) {
    if (!condition)
      throw std::runtime_error(msg);
  }
  Json train(Json &recipe) {
    std::vector<Trial> trials;
    Json revisions = Json::object();
    for (auto &[id, l] : db["lots"].items()) {
      if (l["recipe"] != recipe["id"] || l["period_s"] != sensorPeriod ||
          l["temperature"] != recipe["temperature"] ||
          l["rennet"] != recipe["rennet"] || l["state"] != "closed" ||
          l["annotations"].empty() || l["faults"] != 0)
        continue;
      double cut = l["annotations"].back().at("s");
      Detector summary(Model{Ridge, 1, 0, 0});
      double feature = 0;
      bool ready = false;
      loadSamples(id, [&](Sample s) {
        if (s.t >= cut)
          return;
        summary.sample(s);
        if (!ready && summary.count >= 3 && s.t >= 240) {
          feature = summary.smooth;
          ready = true;
        }
      });
      if (!ready)
        continue;
      trials.push_back({id, cut, l["end"], feature});
      revisions[id] = l["annotations"].size();
    }
    auto signature = [](const std::vector<Trial> &set) {
      double total = 0;
      for (auto &t : set)
        total += t.feature;
      return total / set.size();
    };
    auto similar = [&](const std::vector<Trial> &set) {
      int preferred = -1;
      double nearest = 1e20;
      for (auto &[id, r] : db["recipes"].items()) {
        int active = r["active"];
        if (!active || r["id"] == recipe["id"] || r["archived"] == true)
          continue;
        double distance = std::pow((r["temperature"].get<double>() -
                                    recipe["temperature"].get<double>()) /
                                       5,
                                   2) +
                          std::pow((r["rennet"].get<double>() -
                                    recipe["rennet"].get<double>()) /
                                       .1,
                                   2);
        auto &version = r["versions"][active - 1];
        distance += std::pow(
            (version.value("optical_signature", 0.) - signature(set)) / .05, 2);
        if (distance < nearest) {
          nearest = distance;
          preferred = r["versions"][active - 1]["model"]["strategy"];
        }
      }
      return preferred;
    };
    Json v = calibrate(
        trials, [this](auto &id, auto &cb) { loadSamples(id, cb); },
        recipe["tol"], similar, recipe["coverage"], recipe["within"]);
    v["optical_signature"] = signature(trials);
    Model chosen = v["model"].get<Model>();
    long long worstUs = 0;
    for (auto &trial : trials) {
      Detector check(chosen);
      loadSamples(trial.id, [&](Sample sample) {
        auto start = std::chrono::steady_clock::now();
        check.sample(sample);
        check.tick(sample.t);
        long long elapsed =
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - start)
                .count();
        worstUs = std::max(worstUs, elapsed);
      });
    }
    v["peak_inference_us"] = worstUs;
    v["detector_bytes"] = sizeof(Detector);
    if (worstUs >= sensorPeriod * 1000000LL)
      v["eligible"] = false;
    v["firmware_format"] = "coalhada-v1";
    v["units"] = "Hz";
    v["annotations"] = revisions;
    v["coverage_min"] = recipe["coverage"];
    v["within_min"] = recipe["within"];
    v["format"] = 1;
    return v;
  }

public:
  Station(std::string root, std::string admin,
          std::function<size_t()> available)
      : dir(root), key(admin), freeBytes(available) {
    bool existing = false, valid = false;
    for (int i : {0, 1}) {
      std::ifstream in(dir + "/state" + std::to_string(i));
      if (!in)
        continue;
      existing = true;
      Json candidate = Json::parse(in, nullptr, false);
      if (candidate.is_object() && candidate.contains("revision")) {
        valid = true;
        if (candidate["revision"] > db["revision"])
          db = candidate;
      }
    }
    require(!existing || valid, "Metadados corrompidos.");
    for (auto &[id, l] : db["lots"].items())
      if (l["state"] == "open") {
        int count = 0;
        double end = 0;
        loadSamples(id, [&](Sample s) {
          ++count;
          end = s.t;
        });
        l["count"] = count;
        l["end"] = end;
        l["state"] = "interrupted";
        persist();
      }
    sensorPeriod = db.value("period_s", 1);
  }
  void seedTestCut() {
    if (db["lots"].contains("testeCorte"))
      return;
    const std::string recipe = "testeCorte";
    db["recipes"][recipe] = {{"id", recipe},
                             {"temperature", 35.0},
                             {"rennet", 0.04},
                             {"tol", 20.0},
                             {"coverage", 1.0},
                             {"within", 0.9},
                             {"archived", false},
                             {"active", 0},
                             {"versions", Json::array()}};
    const double end = 1800.0;
    const double cut = 1500.0;
    File output(fopen(path("testeCorte").c_str(), "wb"));
    require(bool(output), "Não foi possível criar a série testeCorte.");
    for (int second = 0; second <= static_cast<int>(end); ++second) {
      const double t = second;
      const double progress = 1.0 / (1.0 + std::exp(-(t - 720.0) / 170.0));
      const double drift =
          0.12 * std::sin(t / 95.0) + 0.035 * std::sin(t / 17.0);
      Sample sample{t, 1180.0 - 165.0 * progress + 12.0 * drift,
                    420.0 + 95.0 * progress + 8.0 * drift,
                    760.0 + 225.0 * progress + 10.0 * drift};
      require(fwrite(&sample, sizeof sample, 1, output.get()) == 1,
              "Falha ao gravar a série testeCorte.");
    }
    require(fflush(output.get()) == 0, "Falha ao concluir a série testeCorte.");
    db["lots"]["testeCorte"] = {
        {"recipe", recipe},
        {"temperature", 35.0},
        {"rennet", 0.04},
        {"period_s", 1},
        {"version", 0},
        {"state", "closed"},
        {"duration", end},
        {"count", 1801},
        {"end", end},
        {"alarm", -1},
        {"forecast", -1},
        {"sensor_ok", true},
        {"faults", 0},
        {"synthetic", true},
        {"annotations", Json::array({{{"s", cut}, {"source", "synthetic"}}})}};
    persist();
  }
  int period() const { return sensorPeriod; }
  bool active() const { return !running.empty(); }
  void sample(double now, double r, double g, double b) {
    if (!active())
      return;
    Sample s{now - origin, r, g, b};
    auto &l = db["lots"][running];
    if (fwrite(&s, sizeof s, 1, writer.get()) != 1 ||
        fflush(writer.get()) != 0) {
      l["state"] = "storage_error";
      writer.reset();
      running.clear();
      persist();
      return;
    }
    l["count"] = l["count"].get<int>() + 1;
    l["end"] = s.t;
    bool good = r > 0 && g > 0 && b > 0;
    if (!good) {
      l["faults"] = l["faults"].get<int>() + 1;
      l["sensor_ok"] = false;
    } else {
      l["sensor_ok"] = true;
      if (detector)
        detector->sample(s);
    }
    tick(now);
  }
  void tick(double now) {
    if (!active())
      return;
    auto &l = db["lots"][running];
    if (detector && l["sensor_ok"] == true) {
      detector->tick(now - origin);
      l["forecast"] = detector->forecast;
      if (l["alarm"] == -1 && detector->alarm >= 0) {
        l["alarm"] = detector->alarm;
        persist();
      }
    }
    if (now - origin >= l["duration"].get<double>()) {
      l["state"] = "closed";
      writer.reset();
      running.clear();
      persist();
    }
  }
  Json handle(const Json &q, double now) {
    try {
      const std::string op = q.at("op");
      if (op == "status")
        return {{"ok", true},
                {"running", running},
                {"period_s", sensorPeriod},
                {"free_bytes", freeBytes()},
                {"storage_fault", storageFailed},
                {"recipes", db["recipes"]},
                {"lots", db["lots"]}};
      if (op == "read") {
        std::string id = q.at("lot");
        require(db["lots"].contains(id), "Lote desconhecido.");
        int from = q.value("from", 0);
        require(from >= 0 && from <= 360000, "Sequência inválida.");
        File f(fopen(path(id).c_str(), "rb"));
        require(bool(f), "Série ausente.");
        fseek(f.get(), long(from) * sizeof(Sample), SEEK_SET);
        Json rows = Json::array();
        Sample s;
        while (rows.size() < 64 && fread(&s, sizeof s, 1, f.get()) == 1)
          rows.push_back({s.t, s.r, s.g, s.b});
        return {{"ok", true}, {"lot", id}, {"from", from}, {"rows", rows}};
      }
      require(!storageFailed,
              "Armazenamento indisponível. Reinicie a estação.");
      if (op != "start" && op != "stop" && op != "mark")
        require(!key.empty() && q.value("key", std::string{}) == key,
                "Credencial administrativa inválida.");
      std::string req = q.at("request");
      require(!req.empty() && req.size() <= 64, "Identificador inválido.");
      if (db["requests"].contains(req))
        return db["requests"][req];
      std::string id = q.value("recipe", std::string{});
      auto &recipes = db["recipes"];
      if (op == "configure") {
        require(!active(), "Finalize o lote.");
        int value = q.at("period_s");
        require(value >= 1 && value <= 10, "Intervalo permitido de 1 a 10 s.");
        sensorPeriod = value;
        db["period_s"] = value;
      } else if (op == "recipe") {
        require(!active(), "Lote em andamento.");
        require(!id.empty() && id.size() <= 64, "Nome inválido.");
        double t = q.at("temperature"), c = q.at("rennet"), tol = q.at("tol"),
               coverage = q.at("coverage"), within = q.at("within");
        require(c > 0 && tol > 0 && coverage > 0 && coverage <= 1 &&
                    within > 0 && within <= 1,
                "Parâmetros inválidos.");
        auto &r = recipes[id];
        if (r.is_null())
          r = {{"versions", Json::array()}};
        r.update(Json{{"id", id},
                      {"temperature", t},
                      {"rennet", c},
                      {"tol", tol},
                      {"coverage", coverage},
                      {"within", within},
                      {"archived", false},
                      {"active", 0}});
      } else if (op == "archive" || op == "calibrate" || op == "release") {
        require(!active(), "Finalize o lote antes de alterar o modelo.");
        auto &r = recipes.at(id);
        if (op == "archive")
          r["archived"] = true;
        if (op == "calibrate") {
          auto begin = std::chrono::steady_clock::now();
          auto v = train(r);
          v["calibration_ms"] =
              std::chrono::duration_cast<std::chrono::milliseconds>(
                  std::chrono::steady_clock::now() - begin)
                  .count();
          v["last_training_lot"] = db["lots"].size();
          v["period_s"] = sensorPeriod;
          v["temperature"] = r["temperature"];
          v["rennet"] = r["rennet"];
          r["versions"].push_back(v);
        }
        if (op == "release") {
          int n = q.at("version");
          require(n > 0 && size_t(n) <= r["versions"].size(),
                  "Versão inválida.");
          auto &v = r["versions"][n - 1];
          Score prospective;
          auto model = v.at("model").get<Model>();
          for (auto &[lot, l] : db["lots"].items()) {
            if (std::stoul(lot.substr(1)) <=
                    v["last_training_lot"].get<size_t>() ||
                l["recipe"] != id || l["state"] != "closed" ||
                l["version"] != 0 || l["annotations"].empty() ||
                l["period_s"] != v["period_s"] ||
                l["temperature"] != r["temperature"] ||
                l["rennet"] != r["rennet"])
              continue;
            Trial trial{lot, l["annotations"].back()["s"], l["end"], 0};
            prospective.add(trial,
                            l["faults"] == 0
                                ? replay(trial, model,
                                         [this](auto &lotId, auto &cb) {
                                           loadSamples(lotId, cb);
                                         })
                                : -1,
                            r["tol"]);
          }
          require(prospective.n > 0,
                  "Colete e anote um novo lote cego antes da liberação.");
          for (auto &[lot, revision] : v["annotations"].items())
            require(db["lots"][lot]["annotations"].size() ==
                        revision.get<size_t>(),
                    "Anotação alterada. Recalibre a receita.");
          v["prospective"] = prospective.report();
          require(prospective.hits >=
                          r["within"].get<double>() * prospective.n &&
                      prospective.alarms >=
                          r["coverage"].get<double>() * prospective.n,
                  "Validação prospectiva fora dos limites.");
          require(
              v["eligible"] == true && v["temperature"] == r["temperature"] &&
                  v["rennet"] == r["rennet"] && v["tolerance_s"] == r["tol"] &&
                  v["validation"]["within"] >= r["within"] &&
                  v["validation"]["coverage"] >= r["coverage"],
              "Modelo inelegível.");
          r["active"] = n;
        }
      } else if (op == "start") {
        auto &r = recipes.at(id);
        require(!active() && r["archived"] == false, "Receita indisponível.");
        int version = q.value("production", false) ? r["active"].get<int>() : 0;
        require(!q.value("production", false) || version > 0,
                "Receita sem modelo liberado.");
        if (version)
          require(r["versions"][version - 1]["period_s"] == sensorPeriod,
                  "Cadência diferente da calibração.");
        int duration = q.value("duration", 3600);
        require(duration >= 1 && duration <= 86400, "Duração inválida.");
        require(freeBytes() >
                    size_t(duration / sensorPeriod + 2) * sizeof(Sample) +
                        65536 + 2 * db.dump().size(),
                "Espaço insuficiente.");
        std::string lot = "L" + std::to_string(db["lots"].size() + 1);
        writer.reset(fopen(path(lot).c_str(), "wb"));
        require(bool(writer), "Falha ao abrir série.");
        running = lot;
        origin = now;
        detector.reset();
        if (version)
          detector.reset(
              new Detector(r["versions"][version - 1]["model"].get<Model>()));
        db["lots"][lot] = {{"recipe", id},
                           {"temperature", r["temperature"]},
                           {"rennet", r["rennet"]},
                           {"period_s", sensorPeriod},
                           {"version", version},
                           {"state", "open"},
                           {"duration", duration},
                           {"count", 0},
                           {"end", 0},
                           {"alarm", -1},
                           {"forecast", -1},
                           {"sensor_ok", false},
                           {"faults", 0},
                           {"annotations", Json::array()}};
      } else if (op == "mark") {
        auto &l = db["lots"].at(q.at("lot").get<std::string>());
        double s = q.value("s", l["end"].get<double>());
        require(s >= 0 && s <= l["end"].get<double>(),
                "Marcação fora da série.");
        l["annotations"].push_back({{"s", s}, {"source", "operator"}});
      } else if (op == "stop") {
        require(active() && q.at("lot") == running, "Lote incorreto.");
        db["lots"][running]["state"] = "closed";
        writer.reset();
        running.clear();
      } else
        throw std::runtime_error("Operação desconhecida.");
      Json reply = {{"ok", true}, {"running", running}};
      db["requests"][req] = reply;
      persist();
      return reply;
    } catch (const std::exception &e) {
      return {{"ok", false}, {"error", e.what()}};
    }
  }
};
} // namespace cut
