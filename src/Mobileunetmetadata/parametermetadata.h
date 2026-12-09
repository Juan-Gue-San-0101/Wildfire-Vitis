#ifndef PARAMETERMETADATA
#define PARAMETERMETADATA

#include <stdint.h>

#define MAX_PARAMETERS 160

#define MAX_NAME_LENGTH 128

#define MAX_DIMS 4

typedef struct {

    char name[MAX_NAME_LENGTH];

    uint32_t offset;

} ParameterMetadata;

#endif