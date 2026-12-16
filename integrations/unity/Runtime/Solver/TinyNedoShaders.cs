using System;
using UnityEngine;

namespace TinyNedo
{
    /// <summary>The compute shaders of one solver: the ports of the web engine's WGSL files.</summary>
    [Serializable]
    public sealed class TinyNedoShaders
    {
        [Tooltip("TinyNedoPhysics.compute (physics_grad.wgsl)")] public ComputeShader physics;
        [Tooltip("TinyNedoTet.compute (tet_grad.wgsl)")] public ComputeShader tet;
        [Tooltip("TinyNedoNet.compute (tiny_nedo_v2.wgsl and tiny_nedo_v3_super.wgsl)")] public ComputeShader net;
        [Tooltip("TinyNedoDat.compute (planar_dat.wgsl)")] public ComputeShader dat;
        [Tooltip("TinyNedoBroadphase.compute (broadphase.js)")] public ComputeShader broadphase;

        public void Check()
        {
            if (physics == null || tet == null || net == null || dat == null || broadphase == null)
                throw new ArgumentException("TinyNedoShaders: every compute shader must be set");
        }
    }
}
