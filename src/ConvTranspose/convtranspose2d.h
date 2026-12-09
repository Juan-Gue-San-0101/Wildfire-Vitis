
#ifndef CONVTRANSPOSE2D_H
#define CONVTRANSPOSE2D_H

#include <stdlib.h>

#include "../Tensores/tensor.h"

typedef struct
{
    int in_channels;

    int out_channels;

    type* weights;

    type* bias;

} ConvTranspose2D;

ConvTranspose2D* ConvTranspose2D_Create(int in_channels, int out_channels);

void ConvTranspose2D_Destroy(ConvTranspose2D* this);

Tensor* ConvTranspose2D_Forward(ConvTranspose2D* this, Tensor* input);

#endif