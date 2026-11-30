#include <QApplication>
#include <components/basicinput/Button.h>
#include <components/basicinput/ComboBox.h>
#include <components/textfields/LineEdit.h>
#include <components/navigation/Pivot.h>
#include <QBoxLayout>
#include <QComboBox>
#include <QDialogButtonBox>
#include <QDoubleSpinBox>
#include <QFileDialog>
#include <QFileInfo>
#include <QFormLayout>
#include <QFrame>
#include <QHBoxLayout>
#include <QInputDialog>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QLabel>
#include <QLineEdit>
#include <QMessageBox>
#include <QMouseEvent>
#include <QPainter>
#include <QPainterPath>
#include <QProcess>
#include <QPushButton>
#include <QSignalBlocker>
#include <QSpinBox>
#include <QStandardPaths>
#include <QTabWidget>
#include <QTabBar>
#include <QTextEdit>
#include <QTextStream>
#include <QTimer>
#include <QUuid>
#include <QVBoxLayout>
#include <QWebSocket>
#include <QWidget>
#include <cmath>
#include <functional>
#include <limits>
using Obj = QJsonObject;
class Plot : public QWidget {
public:
  QVector<QJsonArray> data;
  Obj lot;
  std::function<void(double)> mark;
  Plot() {
    setMinimumHeight(280);
    setAttribute(Qt::WA_OpaquePaintEvent);
  }
  QRectF area() const { return QRectF(72, 28, width() - 102, height() - 78); }
  double horizon() const {
    return std::max({1., lot["forecast"].toDouble(),
                     data.isEmpty() ? 0. : data.back()[0].toDouble()});
  }
  void mouseDoubleClickEvent(QMouseEvent *e) override {
    if (mark && area().contains(e->position()))
      mark((e->position().x() - area().left()) / area().width() * horizon());
  }
  void paintEvent(QPaintEvent *) override {
    QPainter p(this);
    p.fillRect(rect(), QColor("#101b1a"));
    p.setRenderHint(QPainter::Antialiasing);
    auto a = area();
    double lo = std::numeric_limits<double>::max(), hi = 0;
    for (auto v : data)
      for (int c = 1; c <= 3; c++)
        if (v[c].toDouble() > 0) {
          lo = std::min(lo, v[c].toDouble());
          hi = std::max(hi, v[c].toDouble());
        }
    if (lo == std::numeric_limits<double>::max())
      lo = 0;
    if (hi <= lo)
      hi = lo + 1;
    double pad = (hi - lo) * .08;
    lo = std::max(0., lo - pad);
    hi += pad;
    auto x = [&](double t) { return a.left() + a.width() * t / horizon(); };
    for (int i = 0; i <= 4; i++) {
      double y = a.bottom() - a.height() * i / 4;
      p.setPen(QColor("#263b37"));
      p.drawLine(QPointF(a.left(), y), QPointF(a.right(), y));
      p.setPen(QColor("#93a69f"));
      p.drawText(2, int(y), QString::number(lo + (hi - lo) * i / 4, 'g', 4));
    }
    QColor colors[] = {QColor("#fd8882"), QColor("#87dca3"), QColor("#72bfff")};
    for (int c = 1; c <= 3; c++) {
      QPainterPath line;
      bool first = true;
      for (auto v : data) {
        if (v[c].toDouble() <= 0) {
          first = true;
          continue;
        }
        QPointF pt(x(v[0].toDouble()), a.bottom() - a.height() *
                                                        (v[c].toDouble() - lo) /
                                                        (hi - lo));
        if (first)
          line.moveTo(pt);
        else
          line.lineTo(pt);
        first = false;
      }
      p.setPen(QPen(colors[c - 1], 2.5));
      p.drawPath(line);
    }
    auto marker = [&](double t, QColor color, Qt::PenStyle style) {
      if (t < 0)
        return;
      p.setPen(QPen(color, 2, style));
      p.drawLine(QPointF(x(t), a.top()), QPointF(x(t), a.bottom()));
    };
    marker(lot.value("forecast").toDouble(-1), Qt::white, Qt::DashLine);
    marker(lot.value("alarm").toDouble(-1), Qt::yellow, Qt::SolidLine);
    auto annotations = lot["annotations"].toArray();
    if (!annotations.empty())
      marker(annotations.last().toObject()["s"].toDouble(), Qt::magenta,
             Qt::DashDotLine);
    p.setPen(QColor("#93a69f"));
    p.drawText(QRectF(a.left(), height() - 34, a.width(), 22), Qt::AlignCenter,
               QString("TEMPO DE PROCESSO     0 s                              "
                       "        %1 s")
                   .arg(horizon(), 0, 'f', 0));
  }
};
class Window : public QWidget {
  QProcess simulator;
  QWebSocket ws;
  QTimer poll;
  fluent::textfields::LineEdit addr, key;
  QLabel status, info, diagnostic;
  fluent::basicinput::ComboBox recipes, lots;
  fluent::basicinput::ComboBox managementRecipes;
  Plot plot;
  QTextEdit report;
  Obj catalog, history;
  bool pending = false, connecting = false;
  QString requestOp;
  QString running, shown, disconnectedLot, recoveredLot, device;
  double lastAlarm = -1;
  int sensorPeriod = 1;
  QPushButton link{"Iniciar estação local"};
  QSpinBox duration;
  void send(Obj q) {
    if (ws.state() != QAbstractSocket::ConnectedState) {
      QMessageBox::warning(
          this, "Estação desconectada",
          "Conecte-se à estação antes de enviar este comando.");
      return;
    }
    if (q["op"] != "status" && q["op"] != "read")
      requestOp = q["op"].toString();
    if (q["op"] == "calibrate")
      status.setText("Calibração em andamento na estação");
    q["key"] = key.text();
    q["request"] = QUuid::createUuid().toString();
    ws.sendTextMessage(QJsonDocument(q).toJson(QJsonDocument::Compact));
  }
  static void options(QComboBox &box, QStringList names) {
    QString old = box.currentText();
    QStringList before;
    for (int i = 0; i < box.count(); ++i)
      before << box.itemText(i);
    if (before == names)
      return;
    QSignalBlocker block(box);
    box.clear();
    box.addItems(names);
    if (names.contains(old))
      box.setCurrentText(old);
  }
  void refresh() {
    if (!pending) {
      pending = true;
      send({{"op", "status"}});
    }
  }
  void read() {
    if (shown.isEmpty())
      return;
    send({{"op", "read"}, {"lot", shown}, {"from", plot.data.size()}});
  }
  void receive(QString message) {
    Obj j = QJsonDocument::fromJson(message.toUtf8()).object();
    auto op = j["op"].toString();
    if (!j["ok"].toBool()) {
      pending = false;
      status.setText(j["error"].toString());
      QMessageBox::warning(this, "Não foi possível concluir",
                           j["error"].toString());
      return;
    }
    if (op == "status") {
      pending = false;
      if (device != j["device"].toString()) {
        shown.clear();
        plot.data.clear();
        device = j["device"].toString();
      }
      catalog = j["recipes"].toObject();
      sensorPeriod = j["period_s"].toInt(1);
      history = j["lots"].toObject();
      running = j["running"].toString();
      QStringList names;
      for (auto name : catalog.keys())
        if (!catalog[name].toObject()["archived"].toBool())
          names << name;
      options(recipes, names);
      options(managementRecipes, names);
      managementRecipes.setCurrentText(recipes.currentText());
      recipes.setEnabled(!names.isEmpty());
      options(lots, history.keys());
      if (!running.isEmpty())
        lots.setCurrentText(running);
      if (shown != lots.currentText()) {
        shown = lots.currentText();
        plot.data.clear();
      }
      plot.lot = history[shown].toObject();
      auto l = plot.lot;
      if (!disconnectedLot.isEmpty()) {
        if (history[disconnectedLot].toObject()["alarm"].toDouble(-1) >= 0 &&
            lastAlarm < 0)
          recoveredLot = disconnectedLot;
        disconnectedLot.clear();
      }
      info.setText(
          QString("%1    •    %2 s    •    %3    •    %4%5")
              .arg(shown)
              .arg(l["end"].toDouble(), 0, 'f', 0)
              .arg(l["alarm"].toDouble(-1) >= 0
                       ? QString(
                             shown == recoveredLot
                                 ? "ALERTA aos %1 s (recuperado após reconexão)"
                                 : "ALERTA DE CORTE aos %1 s")
                             .arg(l["alarm"].toDouble())
                       : (l["forecast"].toDouble(-1) >= 0
                              ? QString("Corte previsto aos %1 s")
                                    .arg(l["forecast"].toDouble())
                              : QString("Em observação")))
              .arg(l["sensor_ok"].toBool() ? "Sinal válido"
                                           : "Sem sinal válido")
              .arg(l["synthetic"].toBool() ? "    •    SÉRIE SINTÉTICA DE TESTE"
                                           : ""));
      Obj recipe = catalog[recipes.currentText()].toObject();
      QStringList overview;
      int compatibleLots = 0;
      if (!recipe.isEmpty()) {
        overview << QString("%1  •  %2 °C  •  %3 mL/L de coalho")
                        .arg(recipes.currentText())
                        .arg(recipe["temperature"].toDouble())
                        .arg(recipe["rennet"].toDouble());
        overview << QString("Janela de corte ±%1 s. Versão ativa: %2.")
                        .arg(recipe["tol"].toDouble())
                        .arg(recipe["active"].toInt());
        for (auto item : history) {
          auto lot = item.toObject();
          if (lot["recipe"] == recipe["id"] && lot["state"] == "closed" &&
              lot["annotations"].isArray() &&
              !lot["annotations"].toArray().isEmpty() &&
              lot["faults"].toInt() == 0 && lot["period_s"] == j["period_s"] &&
              lot["temperature"] == recipe["temperature"] &&
              lot["rennet"] == recipe["rennet"])
            ++compatibleLots;
        }
        overview << QString("Lotes anotados compatíveis: %1 de 5 necessários.")
                        .arg(compatibleLots);
        if (compatibleLots < 5)
          overview << "Para calibrar, encerre e anote ao menos cinco coletas "
                      "válidas desta receita. Cada série precisa chegar a 240 "
                      "s antes do corte.";
        const QStringList algorithms = {
            "Mediana histórica", "Limiar adaptativo", "Inclinação suavizada",
            "CUSUM", "Ridge"};
        int n = 0;
        for (auto item : recipe["versions"].toArray()) {
          auto version = item.toObject();
          auto score = version["validation"].toObject();
          overview << QString("v%1  ·  %2  ·  %3 lotes  ·  cobertura %4%  ·  "
                              "dentro da janela %5%  ·  MAE %6 s")
                          .arg(++n)
                          .arg(algorithms.value(
                              version["model"].toObject()["strategy"].toInt()))
                          .arg(score["lots"].toInt())
                          .arg(score["coverage"].toDouble() * 100, 0, 'f', 1)
                          .arg(score["within"].toDouble() * 100, 0, 'f', 1)
                          .arg(score["mae_s"].isDouble()
                                   ? QString::number(score["mae_s"].toDouble(),
                                                     'f', 1)
                                   : "—");
        }
        int annotated = 0, hits = 0;
        for (auto lot : history) {
          auto v = lot.toObject();
          auto labels = v["annotations"].toArray();
          if (v["recipe"] == recipe["id"] && v["state"] == "closed" &&
              v["version"].toInt() > 0 && v["version"] == recipe["active"] &&
              !labels.isEmpty()) {
            ++annotated;
            double alarm = v["alarm"].toDouble(-1);
            if (alarm >= 0 &&
                std::abs(alarm - labels.last().toObject()["s"].toDouble()) <=
                    recipe["tol"].toDouble())
              ++hits;
          }
        }
        if (annotated) {
          overview << QString(
                          "Produção anotada: %1 de %2 lotes dentro da janela.")
                          .arg(hits)
                          .arg(annotated);
          if (hits < recipe["within"].toDouble() * annotated)
            overview << "Revisar calibração: desempenho em produção abaixo do "
                        "limite da receita.";
        }
      }
      report.setPlainText(overview.join("\n"));
      diagnostic.setText(
          QString("Estação %1   ·   Aquisição a cada %2 s   ·   Armazenamento "
                  "livre %3 KiB")
              .arg(j["device"].toString("simulada"))
              .arg(j["period_s"].toInt())
              .arg(j["free_bytes"].toDouble() / 1024, 0, 'f', 0));
      if (j.contains("calibration_peak_bytes"))
        diagnostic.setText(
            diagnostic.text() +
            QString("   ·   Pico adicional na calibração %1 KiB")
                .arg(j["calibration_peak_bytes"].toDouble() / 1024, 0, 'f', 0));
      if (j["storage_fault"].toBool())
        status.setText("Falha de armazenamento. Verifique a estação.");
      plot.update();
      if (plot.data.size() < l["count"].toInt())
        read();
    } else if (op == "read" && j["lot"].toString() == shown &&
               j["from"].toInt() == plot.data.size()) {
      for (auto row : j["rows"].toArray())
        plot.data.append(row.toArray());
      plot.update();
      if (!j["rows"].toArray().empty() &&
          plot.data.size() < plot.lot["count"].toInt())
        read();
    } else if (op != "read") {
      status.setText(requestOp == "recipe"      ? "Receita salva"
                     : requestOp == "calibrate" ? "Calibração concluída"
                                                : "Operação concluída");
      QMessageBox::information(this, "Estação", status.text());
      requestOp.clear();
      refresh();
    }
  }
  void replayCsv() {
    QString path = QFileDialog::getOpenFileName(this, "Reproduzir série", {},
                                                "Séries (*.csv)");
    QFile input(path);
    if (!input.open(QIODevice::ReadOnly | QIODevice::Text))
      return;
    QTextStream stream(&input);
    auto header = stream.readLine().trimmed().split(',');
    int t = header.indexOf("time_s"), b = header.indexOf("blue"),
        r = header.indexOf("red"), g = header.indexOf("green");
    if (t < 0 || b < 0) {
      QMessageBox::warning(this, "CSV", "Colunas time_s e blue obrigatórias.");
      return;
    }
    QVector<QJsonArray> rows;
    double last = -1;
    while (!stream.atEnd()) {
      auto fields = stream.readLine().split(',');
      bool okT = false, okB = false;
      double seconds = fields.value(t).toDouble(&okT),
             blue = fields.value(b).toDouble(&okB);
      if (!okT || !okB || seconds <= last) {
        QMessageBox::warning(this, "CSV", "Tempo ou sinal inválido.");
        return;
      }
      rows.append({seconds, fields.value(r).toDouble(),
                   fields.value(g).toDouble(), blue});
      last = seconds;
    }
    if (rows.isEmpty())
      return;
    QDialog d(this);
    d.resize(900, 460);
    d.setWindowTitle("Reprodução • " + QFileInfo(path).fileName());
    QVBoxLayout layout(&d);
    Plot chart;
    QFile metadata(path + ".json");
    if (metadata.open(QIODevice::ReadOnly))
      chart.lot = QJsonDocument::fromJson(metadata.readAll()).object();
    layout.addWidget(&chart);
    QComboBox speed;
    speed.addItems({"1", "10", "60", "120"});
    speed.setCurrentText("60");
    layout.addWidget(new QLabel("Velocidade de reprodução (×)"));
    layout.addWidget(&speed);
    QTimer timer;
    double cursor = 0;
    connect(&timer, &QTimer::timeout, &d, [&] {
      cursor += .1 * speed.currentText().toInt();
      while (chart.data.size() < rows.size() &&
             rows[chart.data.size()][0].toDouble() <= cursor)
        chart.data.append(rows[chart.data.size()]);
      chart.update();
      if (chart.data.size() == rows.size())
        timer.stop();
    });
    timer.start(100);
    d.exec();
  }
  void edit() {
    if (key.text().isEmpty()) {
      QMessageBox::information(
          this, "Credencial necessária",
          "Informe a credencial administrativa na aba Administração antes de "
          "criar ou editar uma receita.");
      return;
    }
    QDialog d(this);
    QFormLayout f(&d);
    QLineEdit name(recipes.currentText());
    f.addRow("Receita", &name);
    Obj old = catalog[name.text()].toObject();
    QDoubleSpinBox temp, ren, tol, cov, hit;
    auto field = [&](QString label, QDoubleSpinBox &s, QString k, double value,
                     double max) {
      s.setDecimals(3);
      s.setRange(.001, max);
      s.setValue(old[k].toDouble(value));
      f.addRow(label, &s);
    };
    field("Temperatura (°C)", temp, "temperature", 35, 100);
    field("Coalho (mL/L)", ren, "rennet", .04, 100);
    field("Tolerância bilateral (s)", tol, "tol", 20, 600);
    field("Cobertura mínima (0–1)", cov, "coverage", 1, 1);
    field("Fração dentro da tolerância", hit, "within", .9, 1);
    QDialogButtonBox buttons(QDialogButtonBox::Ok | QDialogButtonBox::Cancel);
    f.addRow(&buttons);
    connect(&buttons, &QDialogButtonBox::accepted, &d, &QDialog::accept);
    connect(&buttons, &QDialogButtonBox::rejected, &d, &QDialog::reject);
    if (d.exec())
      send({{"op", "recipe"},
            {"recipe", name.text()},
            {"temperature", temp.value()},
            {"rennet", ren.value()},
            {"tol", tol.value()},
            {"coverage", cov.value()},
            {"within", hit.value()}});
  }

public:
  Window() {
    addr.setText("ws://127.0.0.1:8080/ws");
    setWindowTitle("Ponto de corte • Coalhada");
    resize(1280, 850);
    setMinimumSize(980, 700);
    setFont(QFont("Inter", 10));
    setStyleSheet(R"(
      QWidget { background: #f4f5ef; color: #172723; }
      QLabel#eyebrow { color: #82918a; font-size: 10px; font-weight: 700; letter-spacing: 1px; }
      QLabel#title { color: #172723; font-size: 25px; font-weight: 700; }
      QLabel#subtitle { color: #68766f; font-size: 12px; }
      QLabel#status { background: #e8ede7; color: #40584c; border: 1px solid #d9e1d7; border-radius: 14px; padding: 7px 13px; font-weight: 600; }
      QLabel#status[connected="true"] { background: #e4f1e8; color: #24714a; border-color: #cee5d6; }
      QLabel#status[alarm="true"] { background: #fff0da; color: #9b591a; border-color: #f2d6aa; }
      QLabel#diagnostic { color: #697871; padding: 10px; background: #edf0e9; border-radius: 10px; }
      QFrame#surface { background: #ffffff; border: 1px solid #e4e8e0; border-radius: 16px; }
      QTabWidget::pane { border: 1px solid #e3e8e0; background: #ffffff; border-radius: 14px; top: -1px; }
      QTabBar::tab { background: transparent; color: #718078; padding: 12px 20px; margin-right: 4px; border-bottom: 2px solid transparent; font-weight: 600; }
      QTabBar::tab:selected { color: #287759; border-bottom-color: #398b68; }
      QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox { background: #ffffff; border: 1px solid #dce3dc; border-radius: 9px; padding: 9px 11px; selection-background-color: #6aab83; }
      QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus { border-color: #64a783; }
      QPushButton { background: #edf2ec; color: #2b5140; border: 1px solid #e0e8df; border-radius: 9px; padding: 10px 15px; font-weight: 600; }
      QPushButton:hover { background: #e2eee5; border-color: #bdd8c4; }
      QPushButton:pressed { background: #d4e6d9; }
      QPushButton#primary { background: #287759; color: white; border-color: #287759; }
      QPushButton#primary:hover { background: #21664c; }
      QPushButton#danger { color: #a34e42; background: #fff5f2; border-color: #f0ddd6; }
      QTextEdit { background: #fbfcf9; border: 1px solid #e4e8e0; border-radius: 12px; padding: 12px; color: #41544a; }
      QScrollBar:vertical { background: transparent; width: 9px; margin: 3px; }
      QScrollBar::handle:vertical { background: #cbd6cc; border-radius: 4px; min-height: 24px; }
    )");
    auto *outer = new QVBoxLayout(this);
    outer->setContentsMargins(30, 24, 30, 26);
    outer->setSpacing(18);
    auto *top = new QHBoxLayout;
    outer->addLayout(top);
    auto *brand = new QVBoxLayout;
    auto *eyebrow = new QLabel("NOVONANO   /   PROCESSO LÁCTEO");
    eyebrow->setObjectName("eyebrow");
    auto *title = new QLabel("Ponto de corte");
    title->setObjectName("title");
    auto *subtitle = new QLabel("Monitoramento óptico da coalhada");
    subtitle->setObjectName("subtitle");
    brand->addWidget(eyebrow);
    brand->addWidget(title);
    brand->addWidget(subtitle);
    top->addLayout(brand);
    top->addStretch();
    top->addWidget(&addr);
    addr.setPlaceholderText("ws://192.168.4.1/ws");
    addr.setMinimumWidth(220);
    top->addWidget(&link);
    link.setObjectName("primary");
    top->addWidget(&status);
    status.setObjectName("status");
    status.setText("Pronto para testar localmente");
    key.setText("bancada");
    auto *tabs = new QTabWidget;
    auto *navigation = new fluent::navigation::Pivot;
    navigation->addItem("Produção e coleta");
    navigation->addItem("Gerenciamento");
    navigation->addItem("Administração");
    connect(navigation, &fluent::navigation::Pivot::currentChanged, tabs,
            &QTabWidget::setCurrentIndex);
    tabs->tabBar()->hide();
    outer->addWidget(navigation);
    outer->addWidget(tabs);
    auto page = [&](QString label) {
      auto *w = new QWidget;
      tabs->addTab(w, label);
      auto *layout = new QVBoxLayout(w);
      layout->setContentsMargins(18, 20, 18, 18);
      layout->setSpacing(14);
      return layout;
    };
    auto *p = page("Produção e coleta");
    auto *m = page("Gerenciamento");
    auto *a = page("Administração");
    auto button = [&](QBoxLayout *layout, QString text,
                      std::function<void()> fn) {
      auto *b = new fluent::basicinput::Button(text);
      if (text == "Iniciar produção" || text == "Calibrar receita selecionada")
        b->setFluentStyle(fluent::basicinput::Button::Accent);
      layout->addWidget(b);
      connect(b, &QPushButton::clicked, this, fn);
    };
    auto row = [&](QVBoxLayout *l) {
      auto *h = new QHBoxLayout;
      l->addLayout(h);
      return h;
    };
    auto *r = row(p);
    auto *recipeLabel = new QLabel("RECEITA");
    recipeLabel->setObjectName("eyebrow");
    r->addWidget(recipeLabel);
    r->addWidget(&recipes);
    recipes.setMinimumWidth(180);
    r->addStretch();
    duration.setRange(1, 1440);
    duration.setValue(60);
    duration.setSuffix(" min");
    r->addWidget(&duration);
    for (bool production : {false, true})
      button(r, production ? "Iniciar produção" : "Iniciar coleta", [=] {
        send({{"op", "start"},
              {"recipe", recipes.currentText()},
              {"production", production},
              {"duration", 60 * duration.value()}});
      });
    for (auto *b : r->parent()->findChildren<QPushButton *>())
      if (b->text() == "Iniciar produção")
        b->setObjectName("primary");
    button(r, "Encerrar", [&] { send({{"op", "stop"}, {"lot", running}}); });
    p->addWidget(&info);
    info.setStyleSheet("background:#edf3ed;border-radius:10px;padding:12px;"
                       "color:#345242;font-weight:600;");
    p->addWidget(&plot, 1);
    connect(&lots, &QComboBox::currentTextChanged, this, [this](const QString &lot) {
      if (lot == shown)
        return;
      shown = lot;
      plot.data.clear();
      plot.lot = history[shown].toObject();
      plot.update();
      read();
    });
    auto *legend = new QLabel("● Vermelho     ● Verde     ● Azul          ┆ "
                              "previsão     ━ alerta     ┆ corte anotado");
    legend->setStyleSheet("color:#718078;padding:3px 4px;");
    p->addWidget(legend);
    auto *h = row(p);
    h->addWidget(&lots);
    button(h, "Marcar corte agora",
           [&] { send({{"op", "mark"}, {"lot", running}}); });
    plot.mark = [&](double s) {
      if (QMessageBox::question(this, "Anotar corte",
                                QString("Registrar corte em %1 s?").arg(s)) ==
          QMessageBox::Yes)
        send({{"op", "mark"}, {"lot", shown}, {"s", s}});
    };
    button(h, "Exportar CSV", [&] {
      if (plot.data.isEmpty() || plot.data.size() < plot.lot["count"].toInt())
        return;
      QFile f(QFileDialog::getSaveFileName(this, "Exportar", shown + ".csv"));
      if (!f.open(QIODevice::WriteOnly))
        return;
      QTextStream out(&f);
      out << "time_s,red,green,blue\n";
      for (auto v : plot.data)
        out << v[0].toDouble() << ',' << v[1].toDouble() << ','
            << v[2].toDouble() << ',' << v[3].toDouble() << '\n';
      QFile meta(f.fileName() + ".json");
      if (meta.open(QIODevice::WriteOnly))
        meta.write(QJsonDocument(plot.lot).toJson());
    });
    auto *manageLabel = new QLabel("Receita selecionada");
    m->addWidget(manageLabel);
    m->addWidget(&managementRecipes);
    connect(&managementRecipes, &QComboBox::currentTextChanged, this,
            [this](const QString &name) { recipes.setCurrentText(name); });
    connect(&recipes, &QComboBox::currentTextChanged, this,
            [this](const QString &name) {
              managementRecipes.setCurrentText(name);
              if (ws.state() == QAbstractSocket::ConnectedState) refresh();
            });
    button(m, "Reproduzir CSV", [&] { replayCsv(); });
    button(m, "Criar ou editar receita", [&] { edit(); });
    button(m, "Calibrar receita selecionada", [&] {
      if (recipes.currentText().isEmpty()) {
        QMessageBox::information(
            this, "Selecione uma receita",
            "Crie ou selecione uma receita antes de calibrar.");
        return;
      }
      if (key.text().isEmpty()) {
        QMessageBox::information(this, "Credencial necessária",
                                 "Informe a credencial administrativa na aba "
                                 "Administração antes de calibrar.");
        return;
      }
      int annotated = 0;
      for (auto item : history) {
        auto lot = item.toObject();
        if (lot["recipe"] == recipes.currentText() &&
            lot["state"] == "closed" &&
            !lot["annotations"].toArray().isEmpty() &&
            lot["faults"].toInt() == 0 &&
            lot["period_s"].toInt() == sensorPeriod &&
            lot["temperature"].toDouble() == catalog[recipes.currentText()]
                                                 .toObject()["temperature"]
                                                 .toDouble() &&
            lot["rennet"].toDouble() ==
                catalog[recipes.currentText()].toObject()["rennet"].toDouble())
          ++annotated;
      }
      if (annotated < 5) {
        QMessageBox::warning(
            this, "Dados insuficientes",
            QString("Esta receita tem %1 de 5 coletas válidas anotadas. Use "
                    "Iniciar coleta, marque o corte e encerre cada lote antes "
                    "de calibrar.")
                .arg(annotated));
        return;
      }
      send({{"op", "calibrate"}, {"recipe", recipes.currentText()}});
    });
    report.setReadOnly(true);
    report.setMinimumHeight(260);
    m->addWidget(&report);
    a->addWidget(new QLabel("Credencial administrativa da estação"));
    key.setEchoMode(QLineEdit::Password);
    key.setPlaceholderText("Credencial da estação");
    a->addWidget(&key);
    key.setToolTip("Necessária para criar receitas, calibrar, liberar modelos "
                   "e alterar a estação.");
    button(a, "Liberar ou restaurar versão", [&] {
      bool ok;
      int v = QInputDialog::getInt(this, "Modelo", recipes.currentText(), 1, 1,
                                   10000, 1, &ok);
      if (ok)
        send({{"op", "release"},
              {"recipe", recipes.currentText()},
              {"version", v}});
    });
    button(a, "Exportar versões e validações", [&] {
      QFile f(QFileDialog::getSaveFileName(this, "Modelos", "modelos.json"));
      if (f.open(QIODevice::WriteOnly))
        f.write(QJsonDocument(catalog).toJson());
    });
    button(a, "Configurar intervalo de aquisição", [&] {
      bool ok;
      int interval = QInputDialog::getInt(
          this, "Sensor", "Intervalo entre amostras (s)", 1, 1, 10, 1, &ok);
      if (ok)
        send({{"op", "configure"}, {"period_s", interval}});
    });
    button(a, "Arquivar receita selecionada", [&] {
      if (QMessageBox::question(this, "Arquivar", recipes.currentText()) ==
          QMessageBox::Yes)
        send({{"op", "archive"}, {"recipe", recipes.currentText()}});
    });
    a->addWidget(&diagnostic);
    a->addStretch();
    connect(&link, &QPushButton::clicked, [&] {
      connecting = !connecting;
      if (connecting) {
        if (addr.text().trimmed() == "ws://127.0.0.1:8080/ws") {
          QString dataDir = QStandardPaths::writableLocation(
                                QStandardPaths::AppLocalDataLocation) +
                            "/estacao-local";
          QDir().mkpath(dataDir);
          simulator.setProgram(QCoreApplication::applicationDirPath() +
                               "/simulador");
          simulator.setArguments({dataDir, "1"});
          simulator.start();
          if (!simulator.waitForStarted(1500)) {
            connecting = false;
            QMessageBox::critical(
                this, "Estação local",
                "Não foi possível iniciar o simulador. Recompile o projeto "
                "com o alvo simulador.");
            return;
          }
          key.setText("bancada");
        }
        shown.clear();
        plot.data.clear();
        ws.open(QUrl(addr.text()));
      } else
        ws.close();
      link.setText(connecting ? "Desconectar estação"
                              : "Iniciar estação local");
    });
    connect(&ws, &QWebSocket::connected, [&] {
      status.setText("Conectado");
      pending = false;
      refresh();
    });
    connect(&ws, &QWebSocket::disconnected, [&] {
      if (!running.isEmpty() && disconnectedLot.isEmpty()) {
        disconnectedLot = running;
        lastAlarm = history[running].toObject()["alarm"].toDouble(-1);
      }
      status.setText("Fluxo interrompido");
      pending = false;
    });
    connect(&simulator, &QProcess::errorOccurred, this,
            [this](QProcess::ProcessError) {
              status.setText("Simulador local indisponível");
            });
    connect(&ws, &QWebSocket::textMessageReceived, this, &Window::receive);
    connect(&poll, &QTimer::timeout, [&] {
      if (!connecting)
        return;
      if (ws.state() == QAbstractSocket::UnconnectedState)
        ws.open(QUrl(addr.text()));
      else if (ws.state() == QAbstractSocket::ConnectedState)
        refresh();
    });
    poll.start(1000);
  }
};
int main(int argc, char **argv) {
  QApplication app(argc, argv);
  Window w;
  w.show();
  return app.exec();
}
