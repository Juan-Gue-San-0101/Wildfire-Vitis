#include "../Mobileunetmetadata/mobileunet_data.h"

MobileUNetMetadata * MobileUNetMetadata_Create(const char * metadata_file, const char * weights_file) {

    MobileUNetMetadata * this = calloc(1, sizeof(MobileUNetMetadata)); // Reservar estructura limpia

    if (!this)
        return NULL;

    this->data_file = fopen(weights_file, "rb"); // Abrir archivo binario de pesos

    if (!this->data_file) {

        free(this->param);
        free(this);
        return NULL;
    }

    FILE * json_file = fopen(metadata_file, "rb"); // Abrir JSON de metadata

    if (!json_file) {

        fclose(this->data_file);
        free(this->param);
        free(this);
        return NULL;
    }

    fseek(json_file, 0, SEEK_END); // Ir al final del archivo

    long json_size = ftell(json_file); // Obtener tamaño total

    rewind(json_file); // Volver al inicio

    char * json = malloc(json_size + 1); // Reservar buffer completo

    if (!json) {

        fclose(json_file);
        fclose(this->data_file);
        free(this->param);
        free(this);
        return NULL;
    }

    fread(json, 1, json_size, json_file); // Leer JSON completo

    json[json_size] = '\0'; // Null terminator

    fclose(json_file);

    sscanf(strstr(json, "\"version\""), "\"version\": %hu", &this->version); // Leer versión

    sscanf(strstr(json, "\"tensor_count\""), "\"tensor_count\": %hu", &this->tensor_count); // Leer cantidad de parámetros

    this->param = malloc(sizeof(ParameterMetadata) * this->tensor_count);

    if (!this->param){

        free(this->param);
        free(this);
        return NULL;

    }

    char * ptr = json;

    for (uint16_t i = 0; (ptr = strstr(ptr, "\"name\"")) && i < MAX_PARAMETERS; i++, ptr++) {

        ParameterMetadata * param = &this->param[i]; // Parámetro actual

        sscanf(ptr, "\"name\": \"%[^\"]\"", param->name); // Leer nombre

        sscanf(strstr(ptr, "\"offset\""),"\"offset\": %u",&param->offset); // Leer offset dentro del binario
    }

    free(json);

    return this;

}

void MobileUNetMetadata_Destroy(MobileUNetMetadata * this) {

    if (!this)
        return;

    if (this->data_file)
        fclose(this->data_file); // Cerrar archivo binario

    free(this->param);
    free(this); // Liberar estructura principal
}

ParameterMetadata * MobileUNetMetadata_Find(MobileUNetMetadata * metadata, const char * name) {

    if (!metadata || !name)
        return NULL;

    for (uint16_t i = 0; i < metadata->tensor_count; i++){
        if (strcmp(metadata->param[i].name, name) == 0){

            return &metadata->param[i];

        }    
    }
    return NULL;

}

void MobileUNetMetadata_Load(MobileUNetMetadata* metadata, MobileUNet* unet) {

    if (!metadata || !unet)
        return;

    /* Encoder 1 */

    MobileUNetMetadata_LoadConv2D(metadata, unet->enc1->pointwise1, "enc1.block.0");
    MobileUNetMetadata_LoadBatchNorm2D(metadata, unet->enc1->bn1, "enc1.block.1");
    MobileUNetMetadata_LoadDepthwiseConv2D(metadata, unet->enc1->depthwise, "enc1.block.3");
    MobileUNetMetadata_LoadBatchNorm2D(metadata, unet->enc1->bn2, "enc1.block.4");
    MobileUNetMetadata_LoadConv2D(metadata, unet->enc1->pointwise2, "enc1.block.6");
    MobileUNetMetadata_LoadBatchNorm2D(metadata, unet->enc1->bn3, "enc1.block.7");

    /* Encoder 2 */

    MobileUNetMetadata_LoadConv2D(metadata, unet->enc2->pointwise1, "enc2.block.0");
    MobileUNetMetadata_LoadBatchNorm2D(metadata, unet->enc2->bn1, "enc2.block.1");
    MobileUNetMetadata_LoadDepthwiseConv2D(metadata, unet->enc2->depthwise, "enc2.block.3");
    MobileUNetMetadata_LoadBatchNorm2D(metadata, unet->enc2->bn2, "enc2.block.4");
    MobileUNetMetadata_LoadConv2D(metadata, unet->enc2->pointwise2, "enc2.block.6");
    MobileUNetMetadata_LoadBatchNorm2D(metadata, unet->enc2->bn3, "enc2.block.7");

    /* Encoder 3 */

    MobileUNetMetadata_LoadConv2D(metadata, unet->enc3->pointwise1, "enc3.block.0");
    MobileUNetMetadata_LoadBatchNorm2D(metadata, unet->enc3->bn1, "enc3.block.1");
    MobileUNetMetadata_LoadDepthwiseConv2D(metadata, unet->enc3->depthwise, "enc3.block.3");
    MobileUNetMetadata_LoadBatchNorm2D(metadata, unet->enc3->bn2, "enc3.block.4");
    MobileUNetMetadata_LoadConv2D(metadata, unet->enc3->pointwise2, "enc3.block.6");
    MobileUNetMetadata_LoadBatchNorm2D(metadata, unet->enc3->bn3, "enc3.block.7");

    /* Encoder 4 */

    MobileUNetMetadata_LoadConv2D(metadata, unet->enc4->pointwise1, "enc4.block.0");
    MobileUNetMetadata_LoadBatchNorm2D(metadata, unet->enc4->bn1, "enc4.block.1");
    MobileUNetMetadata_LoadDepthwiseConv2D(metadata, unet->enc4->depthwise, "enc4.block.3");
    MobileUNetMetadata_LoadBatchNorm2D(metadata, unet->enc4->bn2, "enc4.block.4");
    MobileUNetMetadata_LoadConv2D(metadata, unet->enc4->pointwise2, "enc4.block.6");
    MobileUNetMetadata_LoadBatchNorm2D(metadata, unet->enc4->bn3, "enc4.block.7");

    /* Bottleneck */

    MobileUNetMetadata_LoadConv2D(metadata, unet->bottleneck->pointwise1, "bottleneck.block.0");
    MobileUNetMetadata_LoadBatchNorm2D(metadata, unet->bottleneck->bn1, "bottleneck.block.1");
    MobileUNetMetadata_LoadDepthwiseConv2D(metadata, unet->bottleneck->depthwise, "bottleneck.block.3");
    MobileUNetMetadata_LoadBatchNorm2D(metadata, unet->bottleneck->bn2, "bottleneck.block.4");
    MobileUNetMetadata_LoadConv2D(metadata, unet->bottleneck->pointwise2, "bottleneck.block.6");
    MobileUNetMetadata_LoadBatchNorm2D(metadata, unet->bottleneck->bn3, "bottleneck.block.7");

    /* Decoder 4 */

    MobileUNetMetadata_LoadConvTranspose2D(metadata, unet->upconv4, "upconv4");
    MobileUNetMetadata_LoadConv2D(metadata, unet->dec4->pointwise1, "dec4.block.0");
    MobileUNetMetadata_LoadBatchNorm2D(metadata, unet->dec4->bn1, "dec4.block.1");
    MobileUNetMetadata_LoadDepthwiseConv2D(metadata, unet->dec4->depthwise, "dec4.block.3");
    MobileUNetMetadata_LoadBatchNorm2D(metadata, unet->dec4->bn2, "dec4.block.4");
    MobileUNetMetadata_LoadConv2D(metadata, unet->dec4->pointwise2, "dec4.block.6");
    MobileUNetMetadata_LoadBatchNorm2D(metadata, unet->dec4->bn3, "dec4.block.7");

    /* Decoder 3 */

    MobileUNetMetadata_LoadConvTranspose2D(metadata, unet->upconv3, "upconv3");
    MobileUNetMetadata_LoadConv2D(metadata, unet->dec3->pointwise1, "dec3.block.0");
    MobileUNetMetadata_LoadBatchNorm2D(metadata, unet->dec3->bn1, "dec3.block.1");
    MobileUNetMetadata_LoadDepthwiseConv2D(metadata, unet->dec3->depthwise, "dec3.block.3");
    MobileUNetMetadata_LoadBatchNorm2D(metadata, unet->dec3->bn2, "dec3.block.4");
    MobileUNetMetadata_LoadConv2D(metadata, unet->dec3->pointwise2, "dec3.block.6");
    MobileUNetMetadata_LoadBatchNorm2D(metadata, unet->dec3->bn3, "dec3.block.7");

    /* Decoder 2 */

    MobileUNetMetadata_LoadConvTranspose2D(metadata, unet->upconv2, "upconv2");
    MobileUNetMetadata_LoadConv2D(metadata, unet->dec2->pointwise1, "dec2.block.0");
    MobileUNetMetadata_LoadBatchNorm2D(metadata, unet->dec2->bn1, "dec2.block.1");
    MobileUNetMetadata_LoadDepthwiseConv2D(metadata, unet->dec2->depthwise, "dec2.block.3");
    MobileUNetMetadata_LoadBatchNorm2D(metadata, unet->dec2->bn2, "dec2.block.4");
    MobileUNetMetadata_LoadConv2D(metadata, unet->dec2->pointwise2, "dec2.block.6");
    MobileUNetMetadata_LoadBatchNorm2D(metadata, unet->dec2->bn3, "dec2.block.7");

    /* Decoder 1 */

    MobileUNetMetadata_LoadConvTranspose2D(metadata, unet->upconv1, "upconv1");
    MobileUNetMetadata_LoadConv2D(metadata, unet->dec1->pointwise1, "dec1.block.0");
    MobileUNetMetadata_LoadBatchNorm2D(metadata, unet->dec1->bn1, "dec1.block.1");
    MobileUNetMetadata_LoadDepthwiseConv2D(metadata, unet->dec1->depthwise, "dec1.block.3");
    MobileUNetMetadata_LoadBatchNorm2D(metadata, unet->dec1->bn2, "dec1.block.4");
    MobileUNetMetadata_LoadConv2D(metadata, unet->dec1->pointwise2, "dec1.block.6");
    MobileUNetMetadata_LoadBatchNorm2D(metadata, unet->dec1->bn3, "dec1.block.7");

    /* Output */

    MobileUNetMetadata_LoadConv2D(metadata, unet->out_conv, "out_conv");
}

void MobileUNetMetadata_LoadConv2D(MobileUNetMetadata* metadata, Conv2D* conv, const char* name) {

    if (!metadata || !conv || !name)
        return;

    char weight_name[256];
    char bias_name[256];

    snprintf(weight_name, sizeof(weight_name), "%s.weight", name);
    snprintf(bias_name, sizeof(bias_name), "%s.bias", name);

    ParameterMetadata* weight = MobileUNetMetadata_Find(metadata, weight_name);
    ParameterMetadata* bias = MobileUNetMetadata_Find(metadata, bias_name);

    if (!weight)
        return;

    uint32_t weight_count = conv->out_channels * conv->in_channels * conv->kernel_size * conv->kernel_size;

    fseek(metadata->data_file, weight->offset, SEEK_SET);
    fread(conv->weights, sizeof(type), weight_count, metadata->data_file);

    if (bias) {
        fseek(metadata->data_file, bias->offset, SEEK_SET);
        fread(conv->bias, sizeof(type), conv->out_channels, metadata->data_file);
    }
}

void MobileUNetMetadata_LoadBatchNorm2D(MobileUNetMetadata * metadata, BatchNorm2D * batch, const char * name) {

    if (!metadata || !batch || !name)
        return;

    char weight_name[256];
    char bias_name[256];
    char mean_name[256];
    char variance_name[256];

    snprintf(weight_name, sizeof(weight_name), "%s.weight", name); // Nombre gamma
    snprintf(bias_name, sizeof(bias_name), "%s.bias", name); // Nombre beta
    snprintf(mean_name, sizeof(mean_name), "%s.running_mean", name); // Nombre media acumulada
    snprintf(variance_name, sizeof(variance_name), "%s.running_var", name); // Nombre varianza acumulada

    ParameterMetadata * weight = MobileUNetMetadata_Find(metadata, weight_name);
    ParameterMetadata * bias = MobileUNetMetadata_Find(metadata, bias_name);
    ParameterMetadata * mean = MobileUNetMetadata_Find(metadata, mean_name);
    ParameterMetadata * variance = MobileUNetMetadata_Find(metadata, variance_name);

    if (!weight || !bias || !mean || !variance)
        return;

    fseek(metadata->data_file, weight->offset, SEEK_SET); // Leer gamma
    fread(batch->weight, sizeof(type), batch->channels, metadata->data_file);

    fseek(metadata->data_file, bias->offset, SEEK_SET); // Leer beta
    fread(batch->bias, sizeof(type), batch->channels, metadata->data_file);

    fseek(metadata->data_file, mean->offset, SEEK_SET); // Leer running mean
    fread(batch->running_mean, sizeof(type), batch->channels, metadata->data_file);

    fseek(metadata->data_file, variance->offset, SEEK_SET); // Leer running variance
    fread(batch->running_variance, sizeof(type), batch->channels, metadata->data_file);
}

void MobileUNetMetadata_LoadConvTranspose2D(MobileUNetMetadata * metadata, ConvTranspose2D * conv, const char * name) {

    if (!metadata || !conv || !name)
        return;

    char weight_name[256];
    char bias_name[256];

    snprintf(weight_name, sizeof(weight_name), "%s.weight", name); // Construir nombre del peso
    snprintf(bias_name, sizeof(bias_name), "%s.bias", name); // Construir nombre del bias

    ParameterMetadata * weight = MobileUNetMetadata_Find(metadata, weight_name);
    ParameterMetadata * bias = MobileUNetMetadata_Find(metadata, bias_name);

    if (!weight || !bias)
        return;

    uint32_t weight_count =conv->in_channels *conv->out_channels *4;

    fseek(metadata->data_file, weight->offset, SEEK_SET); // Ir al offset de pesos
    fread(conv->weights, sizeof(type), weight_count, metadata->data_file); // Leer pesos

    fseek(metadata->data_file, bias->offset, SEEK_SET); // Ir al offset del bias
    fread(conv->bias, sizeof(type), conv->out_channels, metadata->data_file); // Leer bias
}

void MobileUNetMetadata_LoadDepthwiseConv2D(MobileUNetMetadata* metadata, Conv2D* conv, const char* name) {

    if (!metadata || !conv || !name)
        return;

    char weight_name[256];

    snprintf(weight_name, sizeof(weight_name), "%s.weight", name);

    ParameterMetadata* weight = MobileUNetMetadata_Find(metadata, weight_name);

    if (!weight)
        return;

    uint32_t weight_count = conv->out_channels * conv->kernel_size * conv->kernel_size;

    fseek(metadata->data_file, weight->offset, SEEK_SET);
    fread(conv->weights, sizeof(type), weight_count, metadata->data_file);
}