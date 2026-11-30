#include "station.hpp"
#include <QCoreApplication>
#include <QDir>
#include <QElapsedTimer>
#include <QStorageInfo>
#include <QTimer>
#include <QWebSocket>
#include <QWebSocketServer>
int main(int argc, char **argv) {
  QCoreApplication app(argc, argv);
  QString root = argc > 1 ? argv[1] : "sim-data";
  QDir().mkpath(root);
  cut::Station station(root.toStdString(), "bancada",
                       [&] { return QStorageInfo(root).bytesAvailable(); });
  station.seedTestCut();
  QWebSocketServer server("Bancada", QWebSocketServer::NonSecureMode);
  if (!server.listen(QHostAddress::LocalHost, 8080))
    return 1;
  QElapsedTimer time;
  time.start();
  double speed =
      argc > 2 ? std::clamp(QString(argv[2]).toDouble(), 1., 120.) : 1.;
  auto now = [&] { return time.elapsed() * .001 * speed; };
  double start = 0, lastSample = -100;
  QObject::connect(&server, &QWebSocketServer::newConnection, [&] {
    auto *s = server.nextPendingConnection();
    QObject::connect(s, &QWebSocket::disconnected, s, &QObject::deleteLater);
    QObject::connect(s, &QWebSocket::textMessageReceived, [&, s](QString msg) {
      auto q = cut::Json::parse(msg.toStdString(), nullptr, false);
      if (!q.is_object() || !q.contains("op") || !q["op"].is_string())
        return;
      bool before = station.active();
      auto result = station.handle(q, now());
      if (!before && station.active())
        start = now();
      result["op"] = q.value("op", "");
      s->sendTextMessage(QString::fromStdString(result.dump()));
    });
  });
  QTimer timer;
  QObject::connect(&timer, &QTimer::timeout, [&] {
    double t = now();
    double b = 100 + 40 / (1 + std::exp(-(t - start - 750) / 100));
    if (t - lastSample >= station.period()) {
      station.sample(t, 120, 95, b);
      lastSample = t;
    }
    station.tick(t);
  });
  timer.start(int(1000 / speed));
  return app.exec();
}
