using System;

namespace TinyNedo
{
    /// <summary>Reads the network weight files of weights/ (tiny_nedo_v3_w32.f32.bin or .f16.bin) into the
    /// FP32 array <see cref="TinyNedoSolver"/> takes. FP16 weights are widened exactly.</summary>
    public static class TinyNedoWeights
    {
        /// <summary>The weights in <paramref name="bytes"/>: FP32 or FP16, told apart by the size.</summary>
        public static float[] Load(byte[] bytes)
        {
            int f32 = bytes.Length / 4, f16 = bytes.Length / 2;
            if (bytes.Length == TinyNedoSolver.ExpectedV3Weights * 4 || bytes.Length == TinyNedoSolver.ExpectedV2Weights * 4)
                return Load(bytes, widen: false);
            if (bytes.Length == TinyNedoSolver.ExpectedV3Weights * 2 || bytes.Length == TinyNedoSolver.ExpectedV2Weights * 2)
                return Load(bytes, widen: true);
            throw new ArgumentException($"TinyNedoWeights: {bytes.Length} bytes is neither the FP32 nor the FP16 size of the v3 or v2 weights");
        }

        /// <summary>The weights in <paramref name="bytes"/>, as FP16 values to widen or as FP32 values.</summary>
        public static float[] Load(byte[] bytes, bool widen)
        {
            if (!widen)
            {
                var w = new float[bytes.Length / 4];
                Buffer.BlockCopy(bytes, 0, w, 0, w.Length * 4);
                return w;
            }
            var wide = new float[bytes.Length / 2];
            for (int i = 0; i < wide.Length; i++) wide[i] = HalfToFloat(BitConverter.ToUInt16(bytes, i * 2));
            return wide;
        }

        /// <summary>IEEE 754 binary16 to float, exactly (as run_webgpu.mjs's halfToFloat).</summary>
        public static float HalfToFloat(ushort h)
        {
            double sign = (h & 0x8000) != 0 ? -1 : 1;
            int e = (h >> 10) & 0x1f, f = h & 0x3ff;
            if (e == 0) return (float)(sign * Math.Pow(2, -14) * (f / 1024.0));
            if (e == 31) return f != 0 ? float.NaN : (float)(sign * double.PositiveInfinity);
            return (float)(sign * Math.Pow(2, e - 15) * (1 + f / 1024.0));
        }
    }
}
