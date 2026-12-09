
#ifndef WILDFIRE_H
#define WILDFIRE_H

#include <stdlib.h>

#include "../mobileunet/mobileunet.h"
#include "../Mobileunetmetadata/mobileunet_data.h"

typedef enum
{
    
    WILDFIRE_MOBILEUNET

} WildFireModel;

typedef struct
{
    WildFireModel model;

    union
    {
        MobileUNet* mobileunet;
        

    } nn;

} WildFire;

WildFire* WildFire_Create(WildFireModel model, const char* metadata_file, const char* weights_file);

void WildFire_Destroy(WildFire* this);

Tensor* WildFire_LoadImage(const char* folder, int height, int width);

Tensor* WildFire_Predict(WildFire* this, Tensor* input);

Tensor* WildFire_Detect(Tensor* output, type threshold);

int WildFire_CountFirePixels(Tensor* detection);

#endif