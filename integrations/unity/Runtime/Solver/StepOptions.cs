namespace TinyNedo
{
    /// <summary>
    /// The options of one step (encodeStep in engine.js), with engine.js's defaults. Values are doubles
    /// because engine.js computes in doubles and rounds to f32 once, when it packs the uniforms.
    /// </summary>
    public sealed class StepOptions
    {
        public int substeps = 2;
        public int iterations = 8;
        public double dt = 1.0 / 60.0;
        public double gravity = 9.81;
        public double damping = 0.3;
        public double mu = 30.0;
        public double ka = 30.0;
        public double warpScale = 1.0;
        public double weftScale = 1.0;
        public double[] wind = { 0, 0, 0 };
        public double windDrag = 0.0;
        public double windLift = 0.35;
        public double floorY = 0.0;
        public double contactRadius = 0.012;
        public double contactStiffness = 1.8e4;
        public double friction = 0.35;
        public double queryRadius = 0.036;
        /// <summary>xyz centre, w radius (0: none).</summary>
        public double[] spherePos = { 0, -10, 0, 0 };
        /// <summary>xyz velocity (or omega), w the SDF stiffness.</summary>
        public double[] sphereVel = { 0, 0, 0, 5e4 };
        public bool enableEE = true;
        /// <summary>Null: whether pin targets were ever set.</summary>
        public bool? usePinTargets;
        public double[] boxPos = { 0, -10, 0, 0 };
        public double[] boxHalf = { 0.1, 0.1, 0.1 };
        public double[] boxRot0 = { 1, 0, 0 };
        public double[] boxRot1 = { 0, 1, 0 };
        public double[] boxRot2 = { 0, 0, 1 };
        public double[] boxVel = { 0, 0, 0 };
        public double[] pullTarget = { 0, 0, 0 };
        public double pullStiffness = 0.0;
        public uint pullVertex = 0;
        public double pinchRadius = 0.085;
    }

    /// <summary>A capsule collider: endpoints a and b, radius, linear velocity.</summary>
    public struct TinyNedoCapsule
    {
        public UnityEngine.Vector3 a, b, vel;
        public float radius;
    }
}
