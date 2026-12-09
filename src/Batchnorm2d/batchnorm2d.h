
#ifndef BATCHNORM2D_H
#define BATCHNORM2D_H

#include <stdlib.h>
#include <math.h>

#include "../Tensores/tensor.h"

typedef struct
{
    int channels;

    type* weight;

    type* bias;

    type* running_mean;

    type* running_variance;

    type epsilon;

} BatchNorm2D;

BatchNorm2D* BatchNorm2D_Create(int channels);

void BatchNorm2D_Destroy(BatchNorm2D* this);

void BatchNorm2D_Forward(BatchNorm2D* this, Tensor* x);

#endif