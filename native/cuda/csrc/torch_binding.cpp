// PyTorch C++/CUDA Custom Op & Zero-Copy Solver Binding for Tiny-NeDO v2/v3
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include "tiny_nedo_cuda.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace py = pybind11;

static constexpr int64_t V2_WEIGHTS = 11272;
static constexpr int64_t V3_WEIGHTS = 13384;

class PyTinyNedoCudaSolver {
public:
    // Cloth-only mesh (the benchmarks): no tets, no v3 level.
    PyTinyNedoCudaSolver(
        torch::Tensor weights_f16, torch::Tensor positions, torch::Tensor pinned,
        torch::Tensor faces, torch::Tensor face_dm, torch::Tensor face_area,
        torch::Tensor hinges, torch::Tensor hinge_w,
        torch::Tensor csr_row, torch::Tensor csr_nbr,
        torch::Tensor cluster_id, torch::Tensor cluster_inv,
        torch::Tensor coarse_row, torch::Tensor coarse_nbr
    ) {
        init(weights_f16, positions, pinned, faces, face_dm, face_area, hinges, hinge_w, csr_row, csr_nbr,
             cluster_id, cluster_inv, coarse_row, coarse_nbr, {}, {}, {}, {}, {}, {}, {});
    }

    // Full mesh: adds tets ([T,4] indices, [T,12] rest-shape inverses, [T,4] materials) and the
    // v3 super-cluster arrays. Empty tensors mean "none". The v3 level runs when the weights are
    // v3 (13,384) and all four super arrays are non-empty, like engine.js.
    PyTinyNedoCudaSolver(
        torch::Tensor weights_f16, torch::Tensor positions, torch::Tensor pinned,
        torch::Tensor faces, torch::Tensor face_dm, torch::Tensor face_area,
        torch::Tensor hinges, torch::Tensor hinge_w,
        torch::Tensor csr_row, torch::Tensor csr_nbr,
        torch::Tensor cluster_id, torch::Tensor cluster_inv,
        torch::Tensor coarse_row, torch::Tensor coarse_nbr,
        torch::Tensor tets, torch::Tensor tet_dm, torch::Tensor tet_mat,
        torch::Tensor super_id, torch::Tensor super_inv, torch::Tensor super_row, torch::Tensor super_nbr
    ) {
        init(weights_f16, positions, pinned, faces, face_dm, face_area, hinges, hinge_w, csr_row, csr_nbr,
             cluster_id, cluster_inv, coarse_row, coarse_nbr, tets, tet_dm, tet_mat,
             super_id, super_inv, super_row, super_nbr);
    }

    ~PyTinyNedoCudaSolver() {
        if (graph_exec_) cudaGraphExecDestroy(graph_exec_);
    }

    std::tuple<torch::Tensor, torch::Tensor> forward_only(
        torch::Tensor grad, torch::Tensor last_grad, torch::Tensor last_update,
        torch::Tensor log_scale, bool use_wmma
    ) {
        grad_.copy_(grad);
        last_grad_.copy_(last_grad);
        last_update_.copy_(last_update);
        log_scale_[0].narrow(0, 0, 3).copy_(log_scale);
        auto stream = at::cuda::getCurrentCUDAStream().stream();
        tinynedo_cuda_forward_launch(buf_, use_wmma ? 1 : 0, stream);
        return {update_out_.clone(), log_scale_[1].narrow(0, 0, 3).clone()};
    }

    // Benchmark step: a fixed scene (wind, anisotropy, sphere) with optional CUDA Graph replay.
    void step(int substeps, int iterations, float dt, bool use_wmma, bool use_graph) {
        TinyNedoCudaStepParams p{};
        p.substeps = uint32_t(substeps);
        p.iterations = uint32_t(iterations);
        p.dt = dt;
        p.warp_scale = 1.5f;
        p.weft_scale = 1.0f;
        p.wind[0] = 2.0f; p.wind[2] = -3.0f; p.wind_drag = 0.2f; p.wind_lift = 0.1f;
        p.sphere_pos[1] = 0.5f; p.sphere_pos[2] = -0.15f; p.sphere_pos[3] = 0.18f;
        p.use_wmma = use_wmma ? 1 : 0;
        p.use_cuda_graph = use_graph ? 1 : 0;

        auto stream = at::cuda::getCurrentCUDAStream().stream();
        if (!use_graph) {
            tinynedo_cuda_step_launch(buf_, p, stream);
            return;
        }
        if (!graph_exec_ || cached_sub_ != substeps || cached_iter_ != iterations || cached_wmma_ != use_wmma) {
            if (graph_exec_) { cudaGraphExecDestroy(graph_exec_); graph_exec_ = nullptr; }
            cudaStream_t cap_stream;
            cudaStreamCreate(&cap_stream);
            cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeGlobal);
            tinynedo_cuda_step_launch(buf_, p, cap_stream);
            cudaGraph_t graph = nullptr;
            cudaStreamEndCapture(cap_stream, &graph);
            cudaGraphInstantiate(&graph_exec_, graph, nullptr, nullptr, 0);
            cudaGraphDestroy(graph);
            cudaStreamDestroy(cap_stream);
            cached_sub_ = substeps; cached_iter_ = iterations; cached_wmma_ = use_wmma;
        }
        cudaGraphLaunch(graph_exec_, stream);
    }

    // One step with every parameter given (no graph).
    void step_params(const TinyNedoCudaStepParams& p) {
        tinynedo_cuda_step_launch(buf_, p, at::cuda::getCurrentCUDAStream().stream());
    }

    // The physics gradient (no network) with positions = candidate = inertial = `positions`.
    // Overwrites the solver's positions: use a separate solver for stepping.
    torch::Tensor eval_grad(const TinyNedoCudaStepParams& p, torch::Tensor positions) {
        pos_.copy_(positions);
        candidate_.copy_(positions);
        inertial_.copy_(positions);
        tinynedo_cuda_eval_grad_launch(buf_, p, at::cuda::getCurrentCUDAStream().stream());
        return grad_.clone();
    }

    // Up to 32 capsules as float32 [n, 12] rows (ax, ay, az, radius, bx, by, bz, 0, vx, vy, vz, 0).
    // They live in __constant__ memory, which every solver in the process shares.
    void set_capsules(torch::Tensor capsules) {
        auto c = capsules.to(torch::kCPU, torch::kFloat32).contiguous();
        TORCH_CHECK(c.numel() % 12 == 0, "capsules must be float32 [n, 12]");
        uint32_t n = uint32_t(c.numel() / 12);
        TORCH_CHECK(n <= 32, "at most 32 capsules");
        static_assert(sizeof(TinyNedoCudaCapsule) == 48, "capsule rows are 12 floats");
        tinynedo_cuda_upload_capsules(reinterpret_cast<const TinyNedoCudaCapsule*>(c.data_ptr<float>()), n,
                                      at::cuda::getCurrentCUDAStream().stream());
        cudaStreamSynchronize(at::cuda::getCurrentCUDAStream().stream()); // `c` is freed on return
        buf_.active_capsules = n;
    }

    // Per-vertex kinematic pin targets [N, 4] (tx, ty, tz, active > 0.5), used from the next step on.
    void set_pin_targets(torch::Tensor targets) {
        pin_targets_.copy_(targets.reshape({-1, 4}));
        buf_.has_pin_targets = 1;
    }

    torch::Tensor positions() const { return pos_; }
    bool is_v3() const { return buf_.num_supers > 0; }
    uint32_t num_supers() const { return buf_.num_supers; }

private:
    void init(
        torch::Tensor weights_f16, torch::Tensor positions, torch::Tensor pinned,
        torch::Tensor faces, torch::Tensor face_dm, torch::Tensor face_area,
        torch::Tensor hinges, torch::Tensor hinge_w,
        torch::Tensor csr_row, torch::Tensor csr_nbr,
        torch::Tensor cluster_id, torch::Tensor cluster_inv,
        torch::Tensor coarse_row, torch::Tensor coarse_nbr,
        torch::Tensor tets, torch::Tensor tet_dm, torch::Tensor tet_mat,
        torch::Tensor super_id, torch::Tensor super_inv, torch::Tensor super_row, torch::Tensor super_nbr
    ) {
        w_ = weights_f16.contiguous();
        pos_ = positions.contiguous().clone();
        faces_ = faces.contiguous(); face_dm_ = face_dm.contiguous(); face_area_ = face_area.contiguous();
        hinges_ = hinges.contiguous(); hinge_w_ = hinge_w.contiguous();
        csr_row_ = csr_row.contiguous(); csr_nbr_ = csr_nbr.contiguous();
        cid_ = cluster_id.contiguous(); cinv_ = cluster_inv.contiguous();
        crow_ = coarse_row.contiguous(); cnbr_ = coarse_nbr.contiguous();

        TORCH_CHECK(w_.is_cuda() && w_.dtype() == torch::kFloat16 &&
                    (w_.numel() == V2_WEIGHTS || w_.numel() == V3_WEIGHTS),
                    "weights_f16 must be CUDA float16[11272] (v2) or float16[13384] (v3)");
        auto dev = pos_.device();
        auto fopt = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
        auto iopt = torch::TensorOptions().dtype(torch::kInt32).device(dev);

        int64_t N = pos_.size(0);
        int64_t C = cinv_.size(0);
        int64_t rp = (N + 63) / 64;

        const bool hasTets = tets.defined() && tets.numel() > 0;
        if (hasTets) {
            tets_ = tets.contiguous(); tet_dm_ = tet_dm.contiguous(); tet_mat_ = tet_mat.contiguous();
            TORCH_CHECK(tets_.numel() % 4 == 0 && tet_dm_.numel() == tets_.numel() * 3 &&
                        tet_mat_.numel() == tets_.numel(), "tets [T,4], tet_dm [T,12] and tet_mat [T,4] must agree");
        }
        const bool hasSupers = super_id.defined() && super_inv.defined() && super_row.defined() &&
                               super_nbr.defined() && super_id.numel() > 0 && super_inv.numel() > 0 &&
                               super_row.numel() > 0 && super_nbr.numel() > 0;
        const bool v3 = w_.numel() == V3_WEIGHTS && hasSupers;
        int64_t S = v3 ? super_inv.numel() : 0;
        if (v3) {
            sid_ = super_id.contiguous(); sinv_ = super_inv.contiguous();
            srow_ = super_row.contiguous(); snbr_ = super_nbr.contiguous();
            TORCH_CHECK(sid_.numel() == C && srow_.numel() == S + 1, "super_id [C] and super_row [S+1] must agree");
            super_acc_ = torch::zeros({S, 32}, iopt);
            super_h_ = torch::zeros({S, 32}, fopt);
            super_out_ = torch::zeros({S, 32}, fopt);
        }

        vel_ = torch::zeros({N, 4}, fopt);
        vel_.select(1, 3).copy_(pinned.to(dev, torch::kFloat32));
        inertial_ = pos_.clone();
        candidate_ = pos_.clone();
        pred_disp_ = torch::zeros({N, 4}, fopt);
        grad_ = torch::zeros({N, 4}, fopt);
        grad_acc_ = torch::zeros({N, 4}, fopt.dtype(torch::kInt64));
        raw_grad_ = torch::zeros({N, 4}, fopt);
        last_grad_ = torch::zeros({N, 4}, fopt);
        last_update_ = torch::zeros({N, 4}, fopt);
        float init_ls = std::log(1.0e-4f);
        log_scale_ = torch::full({2, 4}, init_ls, fopt);
        update_out_ = torch::zeros({N, 4}, fopt);
        pin_targets_ = torch::zeros({N, 4}, fopt);

        reduce_stats_ = torch::zeros({rp, 4}, fopt);
        h0_ = torch::zeros({N, 32}, fopt);
        v_ = torch::zeros({N, 32}, fopt);
        dir_ = torch::zeros({N, 4}, fopt);
        pool_acc_ = torch::zeros({32}, iopt);
        coarse_acc_ = torch::zeros({C, 32}, iopt);
        coarse_h_ = torch::zeros({C, 32}, fopt);
        coarse_out_ = torch::zeros({C, 32}, fopt);

        buf_.num_verts = uint32_t(N);
        buf_.num_faces = uint32_t(faces_.numel() / 4);
        buf_.num_hinges = uint32_t(hinges_.numel() / 4);
        buf_.num_tets = hasTets ? uint32_t(tets_.numel() / 4) : 0u;
        buf_.num_clusters = uint32_t(C);
        buf_.num_supers = uint32_t(S);
        buf_.reduce_parts = uint32_t(rp);

        buf_.d_weights_f16 = w_.data_ptr();
        buf_.d_faces = reinterpret_cast<uint32_t*>(faces_.data_ptr());
        buf_.d_face_dm = face_dm_.data_ptr<float>();
        buf_.d_face_area = face_area_.data_ptr<float>();
        buf_.d_hinges = reinterpret_cast<uint32_t*>(hinges_.data_ptr());
        buf_.d_hinge_w = hinge_w_.data_ptr<float>();
        if (hasTets) {
            buf_.d_tets = reinterpret_cast<uint32_t*>(tets_.data_ptr());
            buf_.d_tet_dm = tet_dm_.data_ptr<float>();
            buf_.d_tet_mat = tet_mat_.data_ptr<float>();
        }
        buf_.d_csr_row = reinterpret_cast<uint32_t*>(csr_row_.data_ptr());
        buf_.d_csr_nbr = reinterpret_cast<uint32_t*>(csr_nbr_.data_ptr());
        buf_.d_cluster_id = reinterpret_cast<uint32_t*>(cid_.data_ptr());
        buf_.d_cluster_inv = cinv_.data_ptr<float>();
        buf_.d_coarse_row = reinterpret_cast<uint32_t*>(crow_.data_ptr());
        buf_.d_coarse_nbr = reinterpret_cast<uint32_t*>(cnbr_.data_ptr());
        if (v3) {
            buf_.d_super_id = reinterpret_cast<uint32_t*>(sid_.data_ptr());
            buf_.d_super_inv = sinv_.data_ptr<float>();
            buf_.d_super_row = reinterpret_cast<uint32_t*>(srow_.data_ptr());
            buf_.d_super_nbr = reinterpret_cast<uint32_t*>(snbr_.data_ptr());
            buf_.d_super_acc = super_acc_.data_ptr<int32_t>();
            buf_.d_super_h = super_h_.data_ptr<float>();
            buf_.d_super_out = super_out_.data_ptr<float>();
        }

        buf_.d_pos_curr = pos_.data_ptr<float>();
        buf_.d_vel_curr = vel_.data_ptr<float>();
        buf_.d_inertial = inertial_.data_ptr<float>();
        buf_.d_candidate = candidate_.data_ptr<float>();
        buf_.d_pred_disp = pred_disp_.data_ptr<float>();
        buf_.d_grad = grad_.data_ptr<float>();
        buf_.d_grad_acc = reinterpret_cast<unsigned long long*>(grad_acc_.data_ptr<int64_t>());
        buf_.d_raw_grad = raw_grad_.data_ptr<float>();
        buf_.d_last_grad = last_grad_.data_ptr<float>();
        buf_.d_last_update = last_update_.data_ptr<float>();
        buf_.d_log_scale = log_scale_.data_ptr<float>();
        buf_.d_update_out = update_out_.data_ptr<float>();
        buf_.d_pin_targets = pin_targets_.data_ptr<float>();

        buf_.d_reduce_stats = reduce_stats_.data_ptr<float>();
        buf_.d_h0 = h0_.data_ptr<float>();
        buf_.d_v = v_.data_ptr<float>();
        buf_.d_dir = dir_.data_ptr<float>();
        buf_.d_pool_acc = pool_acc_.data_ptr<int32_t>();
        buf_.d_coarse_acc = coarse_acc_.data_ptr<int32_t>();
        buf_.d_coarse_h = coarse_h_.data_ptr<float>();
        buf_.d_coarse_out = coarse_out_.data_ptr<float>();
    }

    torch::Tensor w_, pos_, faces_, face_dm_, face_area_, hinges_, hinge_w_;
    torch::Tensor csr_row_, csr_nbr_, cid_, cinv_, crow_, cnbr_;
    torch::Tensor tets_, tet_dm_, tet_mat_, sid_, sinv_, srow_, snbr_;
    torch::Tensor vel_, inertial_, candidate_, pred_disp_, grad_, grad_acc_, raw_grad_, last_grad_, last_update_;
    torch::Tensor log_scale_, update_out_, pin_targets_;
    torch::Tensor reduce_stats_, h0_, v_, dir_, pool_acc_, coarse_acc_, coarse_h_, coarse_out_;
    torch::Tensor super_acc_, super_h_, super_out_;
    TinyNedoCudaBuffers buf_{};
    cudaGraphExec_t graph_exec_ = nullptr;
    int cached_sub_ = -1, cached_iter_ = -1;
    bool cached_wmma_ = false;
};

template <size_t K>
static void defArray(py::class_<TinyNedoCudaStepParams>& c, const char* name, float (TinyNedoCudaStepParams::*field)[K]) {
    c.def_property(name,
        [field](const TinyNedoCudaStepParams& p) { return std::vector<float>(p.*field, p.*field + K); },
        [field, name](TinyNedoCudaStepParams& p, const std::vector<float>& v) {
            TORCH_CHECK(v.size() == K, name, " needs ", K, " values");
            std::copy(v.begin(), v.end(), p.*field);
        });
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    py::class_<TinyNedoCudaStepParams> params(m, "StepParams");
    params.def(py::init<>())
        .def_readwrite("substeps", &TinyNedoCudaStepParams::substeps)
        .def_readwrite("iterations", &TinyNedoCudaStepParams::iterations)
        .def_readwrite("dt", &TinyNedoCudaStepParams::dt)
        .def_readwrite("gravity", &TinyNedoCudaStepParams::gravity)
        .def_readwrite("damping", &TinyNedoCudaStepParams::damping)
        .def_readwrite("mu", &TinyNedoCudaStepParams::mu)
        .def_readwrite("ka", &TinyNedoCudaStepParams::ka)
        .def_readwrite("warp_scale", &TinyNedoCudaStepParams::warp_scale)
        .def_readwrite("weft_scale", &TinyNedoCudaStepParams::weft_scale)
        .def_readwrite("wind_drag", &TinyNedoCudaStepParams::wind_drag)
        .def_readwrite("wind_lift", &TinyNedoCudaStepParams::wind_lift)
        .def_readwrite("floor_y", &TinyNedoCudaStepParams::floor_y)
        .def_readwrite("contact_r", &TinyNedoCudaStepParams::contact_r)
        .def_readwrite("contact_k", &TinyNedoCudaStepParams::contact_k)
        .def_readwrite("sdf_k", &TinyNedoCudaStepParams::sdf_k)
        .def_readwrite("friction", &TinyNedoCudaStepParams::friction)
        .def_readwrite("query_radius", &TinyNedoCudaStepParams::query_radius)
        .def_readwrite("use_wmma", &TinyNedoCudaStepParams::use_wmma)
        .def_readwrite("use_cuda_graph", &TinyNedoCudaStepParams::use_cuda_graph);
    defArray(params, "wind", &TinyNedoCudaStepParams::wind);
    defArray(params, "sphere_pos", &TinyNedoCudaStepParams::sphere_pos);
    defArray(params, "sphere_vel", &TinyNedoCudaStepParams::sphere_vel);

    py::class_<PyTinyNedoCudaSolver>(m, "TinyNedoCudaSolver")
        .def(py::init<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
                      torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
                      torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
                      torch::Tensor, torch::Tensor>())
        .def(py::init<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
                      torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
                      torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
                      torch::Tensor, torch::Tensor,
                      torch::Tensor, torch::Tensor, torch::Tensor,
                      torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>())
        .def("forward_only", &PyTinyNedoCudaSolver::forward_only)
        .def("step", &PyTinyNedoCudaSolver::step)
        .def("step_params", &PyTinyNedoCudaSolver::step_params)
        .def("eval_grad", &PyTinyNedoCudaSolver::eval_grad)
        .def("set_capsules", &PyTinyNedoCudaSolver::set_capsules)
        .def("set_pin_targets", &PyTinyNedoCudaSolver::set_pin_targets)
        .def("positions", &PyTinyNedoCudaSolver::positions)
        .def_property_readonly("is_v3", &PyTinyNedoCudaSolver::is_v3)
        .def_property_readonly("num_supers", &PyTinyNedoCudaSolver::num_supers);
}
