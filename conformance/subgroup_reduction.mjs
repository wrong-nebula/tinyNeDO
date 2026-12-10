/** Check the real reduction with both contiguous and interleaved local IDs. */
export async function checkSubgroupReduction(device, code) {
  code = code.replace(/\r\n/g, "\n");
  const n = 130, parts = Math.ceil(n / 64), clusters = 5;
  const values = new Float32Array(n * 4);
  for (let i = 0; i < n; i++) {
    values.set([Math.sin(i * 0.41), Math.cos(i * 0.13), Math.sin(i * 0.07) * 0.25, i % 11 === 0 ? 1 : 0], i * 4);
  }
  for (const interleaved of [false, true]) {
    // Interleave the two halves of the workgroup so subgroup leaders can share tid / subgroup_size.
    const source = interleaved ? code.replace(
      "    let i = gid.x;\n    let tid = lid.x;",
      "    let tid = ((lid.x & 31u) << 1u) | (lid.x >> 5u);\n    let i = (gid.x / 64u) * 64u + tid;",
    ) : code;
    if (interleaved && source === code) throw new Error("Could not interleave reduction local IDs");
    const pipeline = await device.createComputePipelineAsync({
      layout: "auto", compute: { module: device.createShaderModule({ code: source }), entryPoint: "nedo_reduce" },
    });
    const buffers = [];
    const buffer = (size, data) => {
      const b = device.createBuffer({
        size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
      });
      buffers.push(b);
      if (data) device.queue.writeBuffer(b, 0, data);
      return b;
    };
    const statsBytes = parts * 16, poolBytes = 32 * 4, coarseBytes = clusters * 32 * 4;
    const readback = device.createBuffer({
      size: statsBytes + poolBytes + coarseBytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    try {
      const uniform = buffer(16, new Uint32Array([n, parts, clusters, 0]));
      const grad = buffer(n * 16, values), raw = buffer(n * 16), stats = buffer(statsBytes);
      const pool = buffer(poolBytes, new Int32Array(32).fill(123));
      const coarse = buffer(coarseBytes, new Int32Array(clusters * 32).fill(123));
      const groups = [
        [[0, uniform]], [[0, grad], [1, raw]], [[0, stats], [4, pool], [5, coarse]],
      ].map((pairs, index) => device.createBindGroup({
        layout: pipeline.getBindGroupLayout(index),
        entries: pairs.map(([binding, b]) => ({ binding, resource: { buffer: b } })),
      }));
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipeline);
      groups.forEach((g, i) => pass.setBindGroup(i, g));
      pass.dispatchWorkgroups(parts);
      pass.end();
      encoder.copyBufferToBuffer(stats, 0, readback, 0, statsBytes);
      encoder.copyBufferToBuffer(pool, 0, readback, statsBytes, poolBytes);
      encoder.copyBufferToBuffer(coarse, 0, readback, statsBytes + poolBytes, coarseBytes);
      device.queue.submit([encoder.finish()]);
      await readback.mapAsync(GPUMapMode.READ);
      const mapped = readback.getMappedRange();
      const result = new Float32Array(mapped, 0, parts * 4);
      for (let p = 0; p < parts; p++) {
        let peak = 0, free = 0, sq = 0;
        const end = Math.min(n, (p + 1) * 64);
        for (let i = p * 64; i < end; i++) {
          if (values[i * 4 + 3] !== 0) continue;
          free++;
          for (let c = 0; c < 3; c++) peak = Math.max(peak, Math.abs(values[i * 4 + c]));
        }
        for (let i = p * 64; i < end; i++) {
          if (values[i * 4 + 3] !== 0) continue;
          for (let c = 0; c < 3; c++) sq += (values[i * 4 + c] / peak) ** 2;
        }
        if (result[p * 4] !== peak || result[p * 4 + 2] !== free ||
            !Number.isFinite(result[p * 4 + 1]) || Math.abs(result[p * 4 + 1] - sq) > 2e-5) {
          throw new Error(`Subgroup reduction failed (interleaved=${interleaved}, part=${p})`);
        }
      }
      if (new Int32Array(mapped, statsBytes).some((value) => value !== 0)) {
        throw new Error(`Subgroup reduction did not clear accumulators (interleaved=${interleaved})`);
      }
    } finally {
      readback.destroy();
      buffers.forEach((b) => b.destroy());
    }
  }
}
