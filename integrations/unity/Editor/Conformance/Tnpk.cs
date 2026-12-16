using System;
using System.Collections.Generic;
using System.IO;
using System.Text;

namespace TinyNedo.Editor
{
    /// <summary>
    /// TNPK, the record container of the conformance suite (conformance/lib/tnpk.mjs):
    ///   "TNPK" | u32 version (=1) | u32 record_count
    ///   per record: u32 name_len | name (utf-8, zero-padded to 4) | u32 dtype (0 f32, 1 u32, 2 u8) | u32 count | data (padded to 4)
    /// </summary>
    public sealed class Tnpk
    {
        public const uint F32 = 0, U32 = 1, U8 = 2;

        readonly Dictionary<string, (uint dtype, byte[] data, int count)> records = new Dictionary<string, (uint, byte[], int)>();
        readonly List<string> order = new List<string>();

        static int Pad4(int n) => (n + 3) & ~3;

        public static Tnpk Decode(byte[] bytes)
        {
            if (bytes.Length < 12 || Encoding.ASCII.GetString(bytes, 0, 4) != "TNPK") throw new InvalidDataException("TNPK: bad magic");
            if (BitConverter.ToUInt32(bytes, 4) != 1) throw new InvalidDataException("TNPK: unsupported version");
            int n = (int)BitConverter.ToUInt32(bytes, 8);
            var pack = new Tnpk();
            int off = 12;
            for (int r = 0; r < n; r++)
            {
                int nameLen = (int)BitConverter.ToUInt32(bytes, off); off += 4;
                string name = Encoding.UTF8.GetString(bytes, off, nameLen); off += Pad4(nameLen);
                uint dtype = BitConverter.ToUInt32(bytes, off); off += 4;
                int count = (int)BitConverter.ToUInt32(bytes, off); off += 4;
                int byteLen = count * (dtype == U8 ? 1 : 4);
                if (off + byteLen > bytes.Length) throw new InvalidDataException("TNPK: truncated file");
                var data = new byte[byteLen];
                Buffer.BlockCopy(bytes, off, data, 0, byteLen);
                off += Pad4(byteLen);
                if (dtype > U8) throw new InvalidDataException($"TNPK: unknown dtype {dtype} for record {name}");
                pack.Put(name, dtype, data, count);
            }
            return pack;
        }

        void Put(string name, uint dtype, byte[] data, int count)
        {
            if (!records.ContainsKey(name)) order.Add(name);
            records[name] = (dtype, data, count);
        }

        public bool Has(string name) => records.ContainsKey(name);

        public float[] F(string name)
        {
            var r = Get(name, F32);
            var a = new float[r.count];
            Buffer.BlockCopy(r.data, 0, a, 0, r.data.Length);
            return a;
        }

        public uint[] U(string name)
        {
            var r = Get(name, U32);
            var a = new uint[r.count];
            Buffer.BlockCopy(r.data, 0, a, 0, r.data.Length);
            return a;
        }

        (uint dtype, byte[] data, int count) Get(string name, uint dtype)
        {
            if (!records.TryGetValue(name, out var r)) throw new KeyNotFoundException($"TNPK: no record {name}");
            if (r.dtype != dtype) throw new InvalidDataException($"TNPK: record {name} has dtype {r.dtype}, not {dtype}");
            return r;
        }

        public Tnpk Add(string name, float[] a)
        {
            var b = new byte[a.Length * 4];
            Buffer.BlockCopy(a, 0, b, 0, b.Length);
            Put(name, F32, b, a.Length);
            return this;
        }

        public Tnpk Add(string name, uint[] a)
        {
            var b = new byte[a.Length * 4];
            Buffer.BlockCopy(a, 0, b, 0, b.Length);
            Put(name, U32, b, a.Length);
            return this;
        }

        public Tnpk AddText(string name, string s)
        {
            var b = Encoding.UTF8.GetBytes(s);
            Put(name, U8, b, b.Length);
            return this;
        }

        public byte[] Encode()
        {
            using var ms = new MemoryStream();
            using var w = new BinaryWriter(ms);
            w.Write(Encoding.ASCII.GetBytes("TNPK"));
            w.Write(1u);
            w.Write((uint)order.Count);
            foreach (var name in order)
            {
                var (dtype, data, count) = records[name];
                var nb = Encoding.UTF8.GetBytes(name);
                w.Write((uint)nb.Length);
                w.Write(nb);
                w.Write(new byte[Pad4(nb.Length) - nb.Length]);
                w.Write(dtype);
                w.Write((uint)count);
                w.Write(data);
                w.Write(new byte[Pad4(data.Length) - data.Length]);
            }
            w.Flush();
            return ms.ToArray();
        }

        /// <summary>64-bit FNV-1a of the bytes as [low, high] words; ties a result file to its scene pack.</summary>
        public static uint[] Fnv1a64Words(byte[] bytes)
        {
            ulong h = 0xcbf29ce484222325UL;
            foreach (byte b in bytes) h = (h ^ b) * 0x100000001b3UL;
            return new[] { (uint)(h & 0xffffffffUL), (uint)(h >> 32) };
        }
    }
}
