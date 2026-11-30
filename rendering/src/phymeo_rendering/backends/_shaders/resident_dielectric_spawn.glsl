// SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
// 1. Redistributions of source code must retain the above copyright notice,
//    this list of conditions and the following disclaimer.
// 2. Redistributions in binary form must reproduce the above copyright notice,
//    this list of conditions and the following disclaimer in the documentation
//    and/or other materials provided with the distribution.
// 3. Neither the name of the copyright holder nor the names of its contributors
//    may be used to endorse or promote products derived from this software
//    without specific prior written permission.
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.
//
// Adapted from NVIDIA/self-intersection-avoidance/SelfIntersectionAvoidance.glsl:
// https://github.com/NVIDIA/self-intersection-avoidance
// Preserve the stated precise/FMA/translation-last arithmetic. c1 is calibrated
// for NVIDIA RTX traversal. Rounded world/local inverse matrices must represent
// the same affine transform. This bounds triangle spawn uncertainty under those
// assumptions, not a proof for all hardware, adjacent facets or sub-error gaps.
// Phymeo adds a legacy-hit reconstruction discrepancy and the extra incoming
// retreat rounding term. The physical Beer segment still ends at hit.P.
layout(constant_id=81) const uint PR_DIELECTRIC_SPAWN_ABI=1u;
float dielectricReflectionMargin(DielectricIntersection hit,vec3 incoming,float retreat) {
    if(PR_DIELECTRIC_SPAWN_ABI!=1u){dielectricFail(8u);return 0.0;}
    Instance instance=scene.instances[hit.slot];Mesh mesh=assets.meshes[instance.binding.x];
    uint first=mesh.range.z+3u*hit.primitive;
    uvec3 vi=mesh.range.x+uvec3(topology.indices[first],topology.indices[first+1u],topology.indices[first+2u]);
    vec3 v0=geometry.vertices[vi.x].position.xyz;
    precise vec3 e1=geometry.vertices[vi.y].position.xyz-v0;
    precise vec3 e2=geometry.vertices[vi.z].position.xyz-v0;
    precise vec3 localP=v0+fma(vec3(hit.bary.x),e1,vec3(hit.bary.y)*e2);
    mat4 world=motion.transforms[hit.slot].world,local=motion.transforms[hit.slot].local;
    precise vec3 worldP;
    for(uint k=0u;k<3u;++k)
        worldP[k]=world[3][k]+fma(world[0][k],localP.x,fma(world[1][k],localP.y,world[2][k]*localP.z));
    vec3 localN=cross(e1,e2);
    float nScale=max(abs(localN.x),max(abs(localN.y),abs(localN.z)));
    if(nScale<=0.0||isinf(nScale)||isnan(nScale)){dielectricFail(8u);return 0.0;}
    localN/=nScale;
    vec3 worldN=transpose(mat3(local))*localN;
    float wScale=max(abs(worldN.x),max(abs(worldN.y),abs(worldN.z)));
    if(wScale<=0.0||isinf(wScale)||isnan(wScale)){dielectricFail(8u);return 0.0;}
    float inverseLength=(1.0/wScale)/length(worldN/wScale);
    worldN*=inverseLength;
    const float c0=5.9604644775390625e-8;
    const float c1=1.7881397695873602e-7;
    const float c2=1.1920931797249068e-7;
    vec3 extent3=abs(e1)+abs(e2)+abs(e1-e2);
    float extent=max(extent3.x,max(extent3.y,extent3.z));
    vec3 localError=fma(vec3(c0),abs(v0),vec3(c1*extent));
    mat3 absWorld=mat3(abs(world[0].xyz),abs(world[1].xyz),abs(world[2].xyz));
    vec3 worldError=fma(vec3(c1),absWorld*abs(localP),c2*abs(world[3].xyz));
    vec3 inverseMagnitude=abs(local[0].xyz)*abs(worldP.x)+abs(local[1].xyz)*abs(worldP.y)+
        abs(local[2].xyz)*abs(worldP.z)+abs(local[3].xyz);
    localError=fma(vec3(c2),inverseMagnitude,localError);
    float margin=fma(inverseLength,dot(localError,abs(localN)),dot(worldError,abs(worldN)));
    margin+=dot(abs(worldP-hit.P),abs(hit.face));
    margin+=dot(c0*(abs(hit.P)+abs(incoming*retreat)),abs(hit.face));
    if(margin<=0.0||isinf(margin)||isnan(margin)){dielectricFail(8u);return 0.0;}
    return margin;
}
