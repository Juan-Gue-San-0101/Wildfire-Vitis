
#ifndef CONV2D_H
#define CONV2D_H

#include "../Tensores/tensor.h"

typedef struct
{
    int in_channels;

    int out_channels;

    int kernel_size;

    int stride;

    int padding;

    type* weights;

    type* bias;

} Conv2D;

Conv2D* Conv2D_Create(int in_channels,int out_channels,int kernel_size,int stride,int padding);

void Conv2D_Destroy(Conv2D* this);

Tensor* Conv2D_Forward( Conv2D* this, Tensor* input);

Tensor *Conv2D_DepthwiseForward(Conv2D *this, Tensor *input);

#endif