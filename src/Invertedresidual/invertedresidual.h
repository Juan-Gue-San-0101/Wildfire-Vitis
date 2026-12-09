#ifndef INVERTED_RESIDUAL_H
#define INVERTED_RESIDUAL_H

#include <stdlib.h>

#include "../Tensores/tensor.h"
#include "../Conv2D/conv2d.h"
#include "../Batchnorm2d/batchnorm2d.h"
#include "../Relu/relu.h"

typedef struct
{
    Conv2D* pointwise1;
    BatchNorm2D* bn1;

    Conv2D* depthwise;
    BatchNorm2D* bn2;

    Conv2D* pointwise2;
    BatchNorm2D* bn3;

    int use_residual;

} InvertedResidual;

InvertedResidual* InvertedResidual_Create(int in_channels,int out_channels,int expand_ratio,int stride);

void InvertedResidual_Destroy(InvertedResidual* this);

Tensor* InvertedResidual_Forward(InvertedResidual* this, Tensor* input);

#endif