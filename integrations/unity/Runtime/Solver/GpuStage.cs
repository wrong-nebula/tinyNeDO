using System;
using UnityEngine;
using UnityEngine.Rendering;

namespace TinyNedo
{
    /// <summary>
    /// One compute kernel and the buffers it binds, by the name of the WGSL binding (each TinyNedo*.compute
    /// declares its bindings under the WGSL names). Binding before every dispatch lets two stages share
    /// a kernel with different buffers, as the broadphase's prefix sums do.
    /// </summary>
    public sealed class GpuStage
    {
        public readonly string Name;
        readonly ComputeShader shader;
        readonly int kernel;
        readonly int[] ids;
        readonly GraphicsBuffer[] buffers;

        public GpuStage(ComputeShader shader, string kernelName, params (string name, GraphicsBuffer buffer)[] binds)
        {
            if (shader == null) throw new ArgumentNullException(nameof(shader), $"no compute shader for {kernelName}");
            this.shader = shader;
            Name = kernelName;
            kernel = shader.FindKernel(kernelName);
            ids = new int[binds.Length];
            buffers = new GraphicsBuffer[binds.Length];
            for (int i = 0; i < binds.Length; i++)
            {
                if (binds[i].buffer == null) throw new ArgumentNullException(binds[i].name, $"{kernelName}: buffer {binds[i].name} is missing");
                ids[i] = Shader.PropertyToID(binds[i].name);
                buffers[i] = binds[i].buffer;
            }
        }

        /// <summary>When true, a binding is recorded only if an earlier dispatch in the same command buffer
        /// already gave the kernel's slot that buffer (bindings persist on the ComputeShader while a command
        /// buffer runs). The cache starts empty for each command buffer, so each one binds everything it
        /// uses and can run alone, again, or after others.</summary>
        public static bool CacheBindings = true;
        /// <summary>Counters for benches: dispatches and buffer bindings recorded.</summary>
        public static long Dispatches, Binds;
        /// <summary>When not null, every dispatch recorded is also listed here (for per-kernel benches).</summary>
        public static System.Collections.Generic.List<(GpuStage stage, int groups, GraphicsBuffer args, uint offset)> Trace;
        static readonly System.Collections.Generic.Dictionary<(ComputeShader, int, int), GraphicsBuffer> bound =
            new System.Collections.Generic.Dictionary<(ComputeShader, int, int), GraphicsBuffer>();
        static CommandBuffer boundIn;

        void Bind(CommandBuffer cmd)
        {
            // A new command buffer, or one cleared to record again, starts with nothing bound.
            if (!ReferenceEquals(cmd, boundIn) || cmd.sizeInBytes == 0)
            {
                bound.Clear();
                boundIn = cmd;
            }
            for (int i = 0; i < ids.Length; i++)
            {
                if (CacheBindings)
                {
                    var key = (shader, kernel, ids[i]);
                    if (bound.TryGetValue(key, out var b) && ReferenceEquals(b, buffers[i])) continue;
                    bound[key] = buffers[i];
                }
                cmd.SetComputeBufferParam(shader, kernel, ids[i], buffers[i]);
                Binds++;
            }
        }

        /// <summary>Zero workgroups record nothing, as in step_sequence.js.</summary>
        public void Dispatch(CommandBuffer cmd, int workgroups)
        {
            if (workgroups <= 0) return;
            Bind(cmd);
            cmd.DispatchCompute(shader, kernel, workgroups, 1, 1);
            Dispatches++;
            Trace?.Add((this, workgroups, null, 0));
        }

        public void DispatchIndirect(CommandBuffer cmd, GraphicsBuffer args, uint byteOffset)
        {
            Bind(cmd);
            cmd.DispatchCompute(shader, kernel, args, byteOffset);
            Dispatches++;
            Trace?.Add((this, 0, args, byteOffset));
        }
    }

    /// <summary>GraphicsBuffers that start zeroed, as WebGPU's do.</summary>
    public static class Gpu
    {
        public static GraphicsBuffer Make(int count, int stride, GraphicsBuffer.Target target = GraphicsBuffer.Target.Structured)
        {
            count = Math.Max(count, 1);
            var b = new GraphicsBuffer(target, count, stride);
            b.SetData(new uint[count * stride / 4]);
            return b;
        }

        public static GraphicsBuffer Make(float[] data, int stride)
        {
            var b = Make(data.Length * 4 / stride, stride);
            if (data.Length > 0) b.SetData(data);
            return b;
        }

        public static GraphicsBuffer Make(uint[] data, int stride)
        {
            var b = Make(data.Length * 4 / stride, stride);
            if (data.Length > 0) b.SetData(data);
            return b;
        }

        public static int Groups(int n) => (n + 63) / 64;
    }
}
