using System;

namespace TinyNedo
{
    /// <summary>
    /// A simulation mesh as mesh.js builds it (the web engine's reference builder): every array keeps the
    /// layout of the matching field there, so a scene pack (conformance/) loads without conversion.
    /// </summary>
    [Serializable]
    public sealed class TinyNedoMesh
    {
        /// <summary>4 per vertex: x, y, z, mass.</summary>
        public float[] positions;
        /// <summary>4 per vertex: rest x, y, z, layer id. Null: the positions.</summary>
        public float[] restPos;
        /// <summary>Squared rest distance of the one-ring exclusion; 0 excludes only pairs sharing a vertex.</summary>
        public float restExclR2 = 0.0064f;
        /// <summary>1 per vertex: above 0.5 pinned.</summary>
        public float[] pinned;
        /// <summary>4 per face: a, b, c, flag (non-zero: not inserted into the broadphase).</summary>
        public uint[] faces;
        public float[] faceDmInv;
        public float[] faceArea;
        public uint[] hinges;
        public float[] hingeWeight;
        public uint[] edges;
        public uint[] csrRowPtr, csrNeighbors;
        public uint[] clusterId;
        public float[] clusterInvSize;
        public uint[] coarseRowPtr, coarseNeighbors;
        public uint[] superId;
        public float[] superInvSize;
        public uint[] superRowPtr, superNeighbors;
        public uint[] tets;
        public float[] tetDmInv;
        public float[] tetMat;

        public int NumVerts => positions.Length / 4;
        public int NumFaces => faces?.Length / 4 ?? 0;
        public int NumHinges => hinges?.Length / 4 ?? 0;
        public int NumEdges => edges?.Length / 2 ?? 0;
        public int NumTets => tets?.Length / 4 ?? 0;
        public int NumClusters => clusterInvSize.Length;
        public bool HasSupers => superId != null && superInvSize != null && superRowPtr != null && superNeighbors != null;
    }
}
