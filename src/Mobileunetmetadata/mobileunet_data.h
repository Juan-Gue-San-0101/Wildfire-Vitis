
#ifndef MOBILEUNET_DATA
#define MOBILEUNET_DATA

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "../Mobileunetmetadata/parametermetadata.h"
#include "../mobileunet/mobileunet.h"

typedef struct {

    uint16_t version;

    uint16_t tensor_count;

    ParameterMetadata * param;

    FILE* data_file;

} MobileUNetMetadata;

MobileUNetMetadata * MobileUNetMetadata_Create(const char* metadata_file, const char* weights_file);

void MobileUNetMetadata_Destroy(MobileUNetMetadata * this);

ParameterMetadata* MobileUNetMetadata_Find(MobileUNetMetadata* metadata, const char* name);

void MobileUNetMetadata_Load(MobileUNetMetadata * this, MobileUNet * unet);

void MobileUNetMetadata_LoadConv2D(MobileUNetMetadata * this, Conv2D * conv, const char* name);

void MobileUNetMetadata_LoadConvTranspose2D(MobileUNetMetadata * this, ConvTranspose2D * conv, const char* name);

void MobileUNetMetadata_LoadBatchNorm2D(MobileUNetMetadata * this, BatchNorm2D * batch, const char* name);

void MobileUNetMetadata_LoadDepthwiseConv2D(MobileUNetMetadata* metadata, Conv2D* conv, const char* name);

#endif