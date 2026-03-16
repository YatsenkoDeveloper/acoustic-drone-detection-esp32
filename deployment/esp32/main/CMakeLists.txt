idf_component_register(
    SRCS "main.cpp" "model_data.cc"
    INCLUDE_DIRS "."
    REQUIRES esp_timer espressif__esp-tflite-micro fatfs sdmmc esp_driver_sdmmc
)