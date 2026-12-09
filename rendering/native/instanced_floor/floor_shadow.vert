#version 450
#extension GL_GOOGLE_include_directive : require
#include "floor_light.glsl"
#include "floor_model.glsl"
layout(location=0) in vec3 position;
void main()
{
    gl_Position = lightClip((objectToWorld * vec4(position, 1.0)).xyz);
}
