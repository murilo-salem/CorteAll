idf_component_register(SRCS station.cpp INCLUDE_DIRS "../../core" "../../vendor" REQUIRES esp_wifi esp_http_server fatfs esp_driver_gpio esp_driver_pcnt nvs_flash esp_timer)
