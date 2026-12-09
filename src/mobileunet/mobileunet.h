
#ifndef MOBILEUNET_H
#define MOBILEUNET_H

#include <stdlib.h>

#include "../Conv2D/conv2d.h"
#include "../Maxpool/maxpool2d.h"
#include "../Invertedresidual/invertedresidual.h"
#include "../ConvTranspose/convtranspose2d.h"

typedef struct
{
    InvertedResidual* enc1;

    InvertedResidual* enc2;

    InvertedResidual* enc3;

    InvertedResidual* enc4;

    InvertedResidual* bottleneck;

    ConvTranspose2D* upconv4;

    InvertedResidual* dec4;

    ConvTranspose2D* upconv3;

    InvertedResidual* dec3;

    ConvTranspose2D* upconv2;

    InvertedResidual* dec2;

    ConvTranspose2D* upconv1;

    InvertedResidual* dec1;

    Conv2D* out_conv;

} MobileUNet;

MobileUNet* MobileUNet_Create(int in_channels, int out_channels);

void MobileUNet_Destroy(MobileUNet* this);

Tensor* MobileUNet_Forward(MobileUNet* this, Tensor* input);

#endif