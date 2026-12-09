
#ifndef TENSOR_H
#define TENSOR_H

#define DEBUG_MODE

typedef float type;

#include <stdlib.h>

#ifdef DEBUG_MODE
#include <stdio.h>
#endif 

typedef struct
{
    int channels;

    int height;

    int width;

    int size;

    type * data;

} Tensor;

Tensor * Tensor_Create(int c, int h, int w);

void Tensor_Destroy(Tensor * this);

type Tensor_Get(Tensor * this, int c, int h, int w);

void Tensor_Set(Tensor * this, int c, int h, int w, type value);

Tensor* Tensor_Concat(Tensor* a, Tensor* b);

    #ifdef DEBUG_MODE

    void Tensor_Print(Tensor * this);

    #endif

void Tensor_LoadImage(Tensor* this, char* path);

#endif