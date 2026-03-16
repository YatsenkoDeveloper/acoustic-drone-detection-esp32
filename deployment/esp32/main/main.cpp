#include <stdio.h>
#include <string.h>
#include <dirent.h>
#include <errno.h>
#include "model_data.h"

#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/system_setup.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "esp_timer.h"
#include "esp_heap_caps.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "soc/rtc_cntl_reg.h"
#include "soc/soc.h"

#include "driver/sdmmc_host.h"
#include "sdmmc_cmd.h"
#include "esp_vfs_fat.h"

#define MOUNT_POINT "/sdcard"
#define TEST_FILE   "/sdcard/test_data.bin"

constexpr int kTensorArenaSize = 120 * 1024;
uint8_t* tensor_arena = (uint8_t*) heap_caps_malloc(
    kTensorArenaSize, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);

int8_t* sample_buf = nullptr;

static esp_err_t mount_sd_card() {
    esp_vfs_fat_sdmmc_mount_config_t mount_config = {
        .format_if_mount_failed = false,
        .max_files = 5,
        .allocation_unit_size = 16 * 1024
    };

    sdmmc_card_t* card;

    sdmmc_host_t host = SDMMC_HOST_DEFAULT();
    host.flags        = SDMMC_HOST_FLAG_4BIT;
    host.max_freq_khz = 4000;

    sdmmc_slot_config_t slot_config = SDMMC_SLOT_CONFIG_DEFAULT();
    slot_config.width = 4;
    slot_config.flags |= SDMMC_SLOT_FLAG_INTERNAL_PULLUP;

    esp_err_t ret = esp_vfs_fat_sdmmc_mount(
        MOUNT_POINT, &host, &slot_config, &mount_config, &card);

    if (ret != ESP_OK) {
        printf("SD mount failed: %s (0x%x)\n", esp_err_to_name(ret), ret);
        return ret;
    }

    printf("SD mounted!\n");
    sdmmc_card_print_info(stdout, card);
    return ESP_OK;
}

extern "C" void app_main() {
    WRITE_PERI_REG(RTC_CNTL_BROWN_OUT_REG, 0);

    printf("\n=== ESP32 Drone Classifier - SD Card Test ===\n");

    if (mount_sd_card() != ESP_OK) {
        printf("Cannot mount SD card!\n");
        return;
    }

    printf("Listing files in /sdcard:\n");
    DIR* d = opendir("/sdcard");
    if (d) {
        struct dirent* e;
        while ((e = readdir(d))) {
            printf("  %s\n", e->d_name);
        }
        closedir(d);
    } else {
        printf("opendir failed, errno=%d\n", errno);
    }

    FILE* f = fopen(TEST_FILE, "rb");
    if (!f) {
	printf("Cannot open %s, errno=%d (%s)\n", 
           TEST_FILE, errno, strerror(errno));
        return;
    }
    printf("Opened: %s\n", TEST_FILE);

    uint32_t total_samples, sample_size;
    float    in_scale, out_scale;
    int32_t  in_zp, out_zp;

    fread(&total_samples, 4, 1, f);
    fread(&sample_size,   4, 1, f);
    fread(&in_scale,      4, 1, f);
    fread(&in_zp,         4, 1, f);
    fread(&out_scale,     4, 1, f);
    fread(&out_zp,        4, 1, f);

    printf("Total: %lu samples, %lu bytes each\n", total_samples, sample_size);

    sample_buf = (int8_t*) heap_caps_malloc(sample_size, MALLOC_CAP_SPIRAM);
    if (!sample_buf) { printf("No memory!\n"); return; }

    const tflite::Model* model = tflite::GetModel(model_int8_tflite);
    if (model->version() != TFLITE_SCHEMA_VERSION) {
        printf("Schema mismatch!\n"); return;
    }

    tflite::MicroMutableOpResolver<8> resolver;
    resolver.AddConv2D();
    resolver.AddMaxPool2D();
    resolver.AddShape();
    resolver.AddStridedSlice();
    resolver.AddPack();
    resolver.AddReshape();
    resolver.AddFullyConnected();
    resolver.AddLogistic();

    tflite::MicroInterpreter interpreter(
        model, resolver, tensor_arena, kTensorArenaSize);

    if (interpreter.AllocateTensors() != kTfLiteOk) {
        printf("AllocateTensors failed!\n"); return;
    }

    TfLiteTensor* input  = interpreter.input(0);
    TfLiteTensor* output = interpreter.output(0);

    int correct = 0;
    int tp = 0, tn = 0, fp = 0, fn = 0;
    int64_t total_time = 0;

    printf("\nRunning %lu samples...\n\n", total_samples);

    for (uint32_t i = 0; i < total_samples; i++) {
        int8_t label;
        fread(&label,     1,           1, f);
        fread(sample_buf, sample_size, 1, f);

        memcpy(input->data.int8, sample_buf, sample_size);

        int64_t t0 = esp_timer_get_time();
        interpreter.Invoke();
        int64_t t1 = esp_timer_get_time();
        total_time += (t1 - t0);

        float prob = (output->data.int8[0] - out_zp) * out_scale;
        int   pred = (prob > 0.5f) ? 1 : 0;
        bool  ok   = (pred == label);

        if (ok) correct++;
        if      (label==1 && pred==1) tp++;
        else if (label==0 && pred==0) tn++;
        else if (label==0 && pred==1) fp++;
        else                          fn++;

        if (i % 100 == 0 || !ok) {
            printf("[%4lu] label=%d pred=%d prob=%.4f %s\n",
                i, label, pred, prob, ok ? "OK" : "FAIL");
        }

        if (i % 10 == 0) vTaskDelay(1);
    }

    fclose(f);

    float acc  = (float)correct / total_samples * 100.0f;
    float prec = (tp+fp) > 0 ? (float)tp/(tp+fp)*100.0f : 0;
    float rec  = (tp+fn) > 0 ? (float)tp/(tp+fn)*100.0f : 0;
    float f1   = (prec+rec) > 0 ? 2*prec*rec/(prec+rec) : 0;
    float avg  = (float)total_time / total_samples / 1000.0f;

    printf("\n=== RESULTS (%lu samples) ===\n", total_samples);
    printf("Accuracy:  %d/%lu = %.2f%%\n", correct, total_samples, acc);
    printf("Precision: %.2f%%\n", prec);
    printf("Recall:    %.2f%%\n", rec);
    printf("F1 Score:  %.2f%%\n", f1);
    printf("Confusion Matrix:\n");
    printf("  TP=%-5d FP=%d\n", tp, fp);
    printf("  FN=%-5d TN=%d\n", fn, tn);
    printf("Avg inference: %.2f ms\n", avg);
    printf("Total time:    %.2f s\n",  (float)total_time/1000000.0f);

    printf("\nDone. Looping...\n");
    while (true) vTaskDelay(pdMS_TO_TICKS(5000));
}