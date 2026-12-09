#include "main.h"

#include <dirent.h>
#include <stdio.h>
#include <xil_printf.h>
#include <string.h>

int main() {

    const char* dataset_path  = "../dataset";
    const char* metadata_path = "../data/wildfire_mobile_unet_model.json";    // cambiado
    const char* weights_path  = "../data/wildfire_mobile_unet_weights.bin";   // cambiado

    WildFire* wf = WildFire_Create(WILDFIRE_MOBILEUNET, metadata_path, weights_path); // cambiado

    if(!wf) {
        xil_printf("Error loading WildFire model\n");
        return 1;
    }

    DIR* dataset = opendir(dataset_path);

    if(!dataset) {
        xil_printf("Error opening dataset: %s\n", dataset_path);
        WildFire_Destroy(wf);
        return 1;
    }

    FILE* csv = fopen("detections_mobile_unet.csv", "w");   // cambiado para no sobrescribir el de UNet

    if(!csv) {
        xil_printf("Error creating detections_mobile_unet.csv\n");
        closedir(dataset);
        WildFire_Destroy(wf);
        return 1;
    }

    fprintf(csv, "image,fire_pixels\n");

    struct dirent* entry;
    int processed = 0;

    while((entry = readdir(dataset)) != NULL) {

        if(strcmp(entry->d_name, ".") == 0 || strcmp(entry->d_name, "..") == 0) continue;

        char folder[1024];
        snprintf(folder, sizeof(folder), "%s/%s", dataset_path, entry->d_name);

        Tensor* input = WildFire_LoadImage(folder, 128, 128);

        if(!input) {
            xil_printf("Error loading: %s\n", entry->d_name);
            continue;
        }

        Tensor* output = WildFire_Predict(wf, input);
        Tensor_Destroy(input);

        if(!output) {
            xil_printf("Error predicting: %s\n", entry->d_name);
            continue;
        }

        Tensor* detection = WildFire_Detect(output, 0.5f);
        Tensor_Destroy(output);

        if(!detection) {
            xil_printf("Error detecting: %s\n", entry->d_name);
            continue;
        }

        int fire_pixels = WildFire_CountFirePixels(detection);
        Tensor_Destroy(detection);

        fprintf(csv, "\"%s\",%d\n", entry->d_name, fire_pixels);

        processed++;
        xil_printf("[%d] %s: %d pixels\n", processed, entry->d_name, fire_pixels);
    }

    fclose(csv);
    closedir(dataset);
    WildFire_Destroy(wf);

    xil_printf("\nImages processed: %d\n", processed);
    xil_printf("Results saved in detections_mobile_unet.csv\n");

    return 0;
}