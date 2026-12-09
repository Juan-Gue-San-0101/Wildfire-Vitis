#include "../Wildfire/wildfire.h"

WildFire* WildFire_Create(WildFireModel model, const char* metadata_file, const char* weights_file) {

    WildFire* this = (WildFire*)malloc(sizeof(WildFire));

    if(!this)
        return NULL;

    this->model = model;

    switch(model) {

       

        case WILDFIRE_MOBILEUNET:

            this->nn.mobileunet = MobileUNet_Create(4, 2);

            if(!this->nn.mobileunet) {
                free(this);
                return NULL;
            }

            MobileUNetMetadata* mobileunet_metadata = MobileUNetMetadata_Create(metadata_file, weights_file);

            if(!mobileunet_metadata) {
                MobileUNet_Destroy(this->nn.mobileunet);
                free(this);
                return NULL;
            }

            MobileUNetMetadata_Load(mobileunet_metadata, this->nn.mobileunet);
            MobileUNetMetadata_Destroy(mobileunet_metadata);

            break;

        default:
            free(this);
            return NULL;
    }

    return this;
}

void WildFire_Destroy(WildFire* this) {

    if(this) {

        switch(this->model) {

          
            case WILDFIRE_MOBILEUNET:
                MobileUNet_Destroy(this->nn.mobileunet);
                break;

            default:
                break;
        }

        free(this);
    }
}

Tensor* WildFire_LoadImage(const char* folder, int height, int width) {

    Tensor* image = Tensor_Create(4, height, width);

    if(!image) {
        return NULL;
    }

    const char* bands[] = {"R.bin", "G.bin", "B.bin", "NIR.bin"};

    char filename[512];

    int band_size = height * width;

    uint16_t* buffer = (uint16_t*)malloc(sizeof(uint16_t) * band_size);

    if(!buffer) {

        Tensor_Destroy(image);

        return NULL;
    }

    for(int band = 0; band < 4; band++) {

        snprintf(filename, sizeof(filename), "%s/%s", folder, bands[band]);

        FILE* file = fopen(filename, "rb");

        if(!file) {

            printf("Error opening file: %s\n", filename);

            free(buffer);

            Tensor_Destroy(image);

            return NULL;
        }

        size_t elements_read = fread(buffer, sizeof(uint16_t), band_size, file);

        fclose(file);

        if(elements_read != (size_t)band_size) {

            free(buffer);

            Tensor_Destroy(image);

            return NULL;
        }

        type* destination = image->data + band * band_size;

        for(int i = 0; i < band_size; i++) {

            type value = (type)buffer[i] / 12500.0f;
            destination[i] = value > 1.0f ? 1.0f : value;
            //destination[i] = (type)buffer[i];

        }
    }

    free(buffer);

    return image;
}

Tensor* WildFire_Detect(Tensor* output, type threshold) {

    if(!output || output->channels != 2) {
        return NULL;
    }

    Tensor* detection = Tensor_Create(1, output->height, output->width);

    if(!detection) {
        return NULL;
    }

    int channel_size = output->height * output->width;

    type* no_fire = output->data;
    type* fire = output->data + channel_size;

    for(int i = 0; i < channel_size; i++) {

        // Softmax

        type max_value = no_fire[i] > fire[i] ? no_fire[i] : fire[i];

        type exp_no_fire = expf(no_fire[i] - max_value);
        type exp_fire = expf(fire[i] - max_value);

        type probability = exp_fire / (exp_no_fire + exp_fire);

        detection->data[i] = probability > threshold ? 1.0f : 0.0f;

    }

    return detection;
}

int WildFire_CountFirePixels(Tensor* detection) {

    if(!detection) {
        return 0;
    }

    int count = 0;

    for(int i = 0; i < detection->size; i++) {
        if(detection->data[i] > 0.5f) count++;
    }

    return count;
}

Tensor* WildFire_Predict(WildFire* this, Tensor* input) {

    if(!this || !input)
        return NULL;

    switch(this->model) {

        

        case WILDFIRE_MOBILEUNET:
            return MobileUNet_Forward(this->nn.mobileunet, input);

        default:
            return NULL;
    }
}