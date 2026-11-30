#include "station.hpp"
#include "driver/gpio.h"
#include "driver/pulse_cnt.h"
#include "esp_heap_caps.h"
#include "esp_http_server.h"
#include "esp_log.h"
#include "esp_mac.h"
#include "esp_random.h"
#include "esp_system.h"
#include "esp_timer.h"
#include "esp_vfs_fat.h"
#include "esp_wifi.h"
#include "nvs.h"
#include "nvs_flash.h"
#include <cstring>
#include <mutex>
static std::unique_ptr<cut::Station> station;
static std::mutex guard;
static pcnt_unit_handle_t counter;
static char deviceId[13];
static uint32_t bootId;
static size_t lastCalibrationPeak;
static void clockTask(void *) {
  for (;;) {
    {
      std::lock_guard<std::mutex> lock(guard);
      try {
        station->tick(esp_timer_get_time() / 1.e6);
      } catch (const std::exception &e) {
        ESP_LOGE("storage", "%s", e.what());
      }
    }
    vTaskDelay(pdMS_TO_TICKS(100));
  }
}
static double seconds() { return esp_timer_get_time() / 1.e6; }
static double channel(bool a, bool b) {
  gpio_set_level(gpio_num_t(CONFIG_CUT_S2), a);
  gpio_set_level(gpio_num_t(CONFIG_CUT_S3), b);
  vTaskDelay(pdMS_TO_TICKS(20));
  pcnt_unit_clear_count(counter);
  double begin = seconds();
  pcnt_unit_start(counter);
  vTaskDelay(pdMS_TO_TICKS(120));
  pcnt_unit_stop(counter);
  double dt = seconds() - begin;
  int count = 0;
  pcnt_unit_get_count(counter, &count);
  return count > 0 && count < 30000 ? count / dt : 0;
}
static void acquire(void *) {
  TickType_t next = xTaskGetTickCount();
  while (true) {
    double r = channel(false, false), g = channel(true, true),
           b = channel(false, true);
    {
      std::lock_guard<std::mutex> lock(guard);
      try {
        station->sample(seconds(), r, g, b);
      } catch (const std::exception &e) {
        ESP_LOGE("storage", "%s", e.what());
      }
      station->tick(seconds());
    }
    int period;
    {
      std::lock_guard<std::mutex> lock(guard);
      period = station->period();
    }
    vTaskDelayUntil(&next, pdMS_TO_TICKS(1000 * period));
  }
}
static esp_err_t websocket(httpd_req_t *req) {
  if (req->method == HTTP_GET)
    return ESP_OK;
  httpd_ws_frame_t f{};
  if (httpd_ws_recv_frame(req, &f, 0) != ESP_OK || f.len > 4096 ||
      f.type != HTTPD_WS_TYPE_TEXT)
    return ESP_FAIL;
  std::string in(f.len, '\0');
  f.payload = (uint8_t *)in.data();
  if (httpd_ws_recv_frame(req, &f, in.size()) != ESP_OK)
    return ESP_FAIL;
  auto q = cut::Json::parse(in, nullptr, false);
  if (!q.is_object() || !q.contains("op") || !q["op"].is_string())
    return ESP_FAIL;
  cut::Json result;
  {
    std::lock_guard<std::mutex> lock(guard);
    bool measure = q["op"] == "calibrate" &&
                   heap_caps_monitor_local_minimum_free_size_start() == ESP_OK;
    size_t initial = heap_caps_get_free_size(MALLOC_CAP_8BIT);
    result = station->handle(q, seconds());
    if (measure) {
      size_t minimum = heap_caps_get_minimum_free_size(MALLOC_CAP_8BIT);
      lastCalibrationPeak = initial > minimum ? initial - minimum : 0;
      heap_caps_monitor_local_minimum_free_size_stop();
    }
  }
  result["calibration_peak_bytes"] = lastCalibrationPeak;
  result["free_heap"] = esp_get_free_heap_size();
  result["min_free_heap"] = esp_get_minimum_free_heap_size();
  result["device"] = deviceId;
  result["boot"] = bootId;
  result["op"] = q.value("op", "");
  std::string reply = result.dump();
  f.payload = (uint8_t *)reply.data();
  f.len = reply.size();
  return httpd_ws_send_frame(req, &f);
}
extern "C" void app_main() {
  ESP_ERROR_CHECK(nvs_flash_init());
  nvs_handle_t config;
  ESP_ERROR_CHECK(nvs_open("station", NVS_READWRITE, &config));
  auto credential = [&](const char *setting, const char *name) {
    if (*setting)
      return std::string(setting);
    char value[33]{};
    size_t len = sizeof(value);
    if (nvs_get_str(config, name, value, &len) == ESP_ERR_NVS_NOT_FOUND) {
      snprintf(value, sizeof(value), "%08lx%08lx%08lx",
               (unsigned long)esp_random(), (unsigned long)esp_random(),
               (unsigned long)esp_random());
      ESP_ERROR_CHECK(nvs_set_str(config, name, value));
      ESP_ERROR_CHECK(nvs_commit(config));
      ESP_LOGI("setup", "%s = %s", name, value);
    }
    return std::string(value);
  };
  auto wifiPassword = credential(CONFIG_CUT_WIFI_PASSWORD, "wifi_password");
  auto admin = credential(CONFIG_CUT_ADMIN, "admin");
  if (wifiPassword.size() < 8 || wifiPassword.size() > 63 || admin.empty()) {
    ESP_LOGE("setup", "Credenciais inválidas");
    return;
  }
  uint8_t initialized = 0;
  nvs_get_u8(config, "formatted", &initialized);
  esp_vfs_fat_mount_config_t mount{};
  mount.max_files = 8;
  mount.format_if_mount_failed = !initialized;
  mount.allocation_unit_size = 4096;
  wl_handle_t wl;
  ESP_ERROR_CHECK(
      esp_vfs_fat_spiflash_mount_rw_wl("/data", "series", &mount, &wl));
  ESP_ERROR_CHECK(nvs_set_u8(config, "formatted", 1));
  ESP_ERROR_CHECK(nvs_commit(config));
  nvs_close(config);
  station.reset(new cut::Station("/data", admin, [] {
    uint64_t total = 0, free = 0;
    esp_vfs_fat_info("/data", &total, &free);
    return size_t(free);
  }));
  for (int pin : {CONFIG_CUT_S0, CONFIG_CUT_S1, CONFIG_CUT_S2, CONFIG_CUT_S3}) {
    gpio_reset_pin(gpio_num_t(pin));
    gpio_set_direction(gpio_num_t(pin), GPIO_MODE_OUTPUT);
  }
  gpio_set_level(gpio_num_t(CONFIG_CUT_S0), 1);
  gpio_set_level(gpio_num_t(CONFIG_CUT_S1), 0);
  pcnt_unit_config_t unit{};
  unit.low_limit = -1;
  unit.high_limit = 30000;
  ESP_ERROR_CHECK(pcnt_new_unit(&unit, &counter));
  pcnt_chan_config_t chan{};
  chan.edge_gpio_num = CONFIG_CUT_OUT;
  chan.level_gpio_num = -1;
  pcnt_channel_handle_t ch;
  ESP_ERROR_CHECK(pcnt_new_channel(counter, &chan, &ch));
  ESP_ERROR_CHECK(pcnt_channel_set_edge_action(
      ch, PCNT_CHANNEL_EDGE_ACTION_INCREASE, PCNT_CHANNEL_EDGE_ACTION_HOLD));
  ESP_ERROR_CHECK(pcnt_unit_enable(counter));
  ESP_ERROR_CHECK(esp_netif_init());
  ESP_ERROR_CHECK(esp_event_loop_create_default());
  esp_netif_create_default_wifi_ap();
  wifi_init_config_t init = WIFI_INIT_CONFIG_DEFAULT();
  ESP_ERROR_CHECK(esp_wifi_init(&init));
  uint8_t mac[6];
  ESP_ERROR_CHECK(esp_read_mac(mac, ESP_MAC_WIFI_SOFTAP));
  snprintf(deviceId, sizeof(deviceId), "%02x%02x%02x%02x%02x%02x", mac[0],
           mac[1], mac[2], mac[3], mac[4], mac[5]);
  bootId = esp_random();
  wifi_config_t wifi{};
  strcpy((char *)wifi.ap.ssid, "Coalhada-S3");
  strcpy((char *)wifi.ap.password, wifiPassword.c_str());
  wifi.ap.authmode = WIFI_AUTH_WPA2_PSK;
  wifi.ap.max_connection = 3;
  wifi.ap.channel = 1;
  ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_AP));
  ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_AP, &wifi));
  ESP_ERROR_CHECK(esp_wifi_start());
  httpd_config_t http = HTTPD_DEFAULT_CONFIG();
  http.stack_size = 16384;
  httpd_handle_t server;
  ESP_ERROR_CHECK(httpd_start(&server, &http));
  httpd_uri_t route{};
  route.uri = "/ws";
  route.method = HTTP_GET;
  route.handler = websocket;
  route.is_websocket = true;
  ESP_ERROR_CHECK(httpd_register_uri_handler(server, &route));
  xTaskCreate(clockTask, "clock", 8192, nullptr, 5, nullptr);
  xTaskCreate(acquire, "rgb", 8192, nullptr, 6, nullptr);
}
