#ifdef FLOOR_SHARED_MATRICES
layout(std430, set=0, binding=1) readonly buffer InstanceMatrices {
    mat4 transforms[];
};
#define objectToWorld transforms[gl_InstanceIndex]
#else
layout(location=2) in mat4 objectToWorld;
#endif
