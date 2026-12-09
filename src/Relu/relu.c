#include "../Relu/relu.h"

void ReLU_Forward(Tensor* x)
{
    type* ptr = x->data;
    type* end = ptr + x->size;

    while(ptr < end)
    {
        if(*ptr < 0.0f)
        {
            *ptr = 0.0f;
        }

        ptr++;
    }
}

void ReLU6_Forward(Tensor* x) {

    type* ptr = x->data;
    type* end = ptr + x->size;

    while(ptr < end) {

        if(*ptr < 0.0f) {
            *ptr = 0.0f;
        }
        else if(*ptr > 6.0f) {
            *ptr = 6.0f;
        }

        ptr++;
    }
}