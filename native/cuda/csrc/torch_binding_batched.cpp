// PyTorch Zero-Copy Batched Multi-Environment RL Binding (B = 1..1024 + CUDA Graphs)
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>

struct BatchedSimDesc {
    uint32_t B, N, F, H, C1, C2, rp;
    uint32_t substeps, iterations;
    float dt, gravity, damping, mu, bulk, stretch_slope, floor_y, safe_r;
    uint32_t grip_v0, grip_v1;
    uint32_t target_v0, target_v1;
    int use_level2;
    int use_wmma;
};

struct BatchedBuffers {
    const __half* weights;
    const uint4* faces;
    const float4* face_dm;
    const float* face_area;
    const uint4* hinges;
    const float* hinge_w;
    const uint32_t* csr_row;
    const uint32_t* csr_nbr;
    const uint32_t* cluster_id;
    const float* cluster_inv;
    const uint32_t* coarse_row;
    const uint32_t* coarse_nbr;
    const uint32_t* super_id;
    const float* super_inv;
    const uint32_t* super_row;
    const uint32_t* super_nbr;

    const float4* rest_pos;
    const float* rest_pinned;
    float4* pos_curr;
    float4* vel_curr;
    float4* inertial;
    float4* candidate;
    float4* pred_disp;
    float4* grad;
    float4* raw_grad;
    float4* last_grad;
    float4* last_update;
    float4* log_scale;
    float4* update_out;
    float4* gripper_targets;

    float4* reduce_stats;
    float* h0;
    float* v_buf;
    float4* dir;
    int32_t* pool_acc;
    int32_t* coarse_acc;
    float* coarse_h;
    float* coarse_out;
    int32_t* super_acc;
    float* super_h;
    float* super_out;

    const float* actions;
    float* rewards;
    unsigned long long* grad_acc;  // last; keep in step with tiny_nedo_batched_cuda.cu
};

extern "C" void tinynedo_batched_reset(const BatchedSimDesc&, const BatchedBuffers&, const uint8_t*, cudaStream_t);
extern "C" void tinynedo_batched_step_launch(const BatchedSimDesc&, const BatchedBuffers&, cudaStream_t);

class PyBatchedTinyNedoEnv {
public:
    PyBatchedTinyNedoEnv(
        int num_envs,
        torch::Tensor weights_f16,
        torch::Tensor rest_pos,
        torch::Tensor rest_pinned,
        torch::Tensor faces,
        torch::Tensor face_dm,
        torch::Tensor face_area,
        torch::Tensor hinges,
        torch::Tensor hinge_w,
        torch::Tensor csr_row,
        torch::Tensor csr_nbr,
        torch::Tensor cluster_id,
        torch::Tensor cluster_inv,
        torch::Tensor coarse_row,
        torch::Tensor coarse_nbr,
        torch::Tensor super_id,
        torch::Tensor super_inv,
        torch::Tensor super_row,
        torch::Tensor super_nbr,
        int grip_v0, int grip_v1, int target_v0, int target_v1,
        int substeps, int iterations, float dt, bool use_level2
    ) : w_(weights_f16.contiguous()),
        rest_pos_(rest_pos.contiguous()),
        rest_pinned_(rest_pinned.contiguous()),
        faces_(faces.contiguous()),
        face_dm_(face_dm.contiguous()),
        face_area_(face_area.contiguous()),
        hinges_(hinges.contiguous()),
        hinge_w_(hinge_w.contiguous()),
        csr_row_(csr_row.contiguous()),
        csr_nbr_(csr_nbr.contiguous()),
        cid_(cluster_id.contiguous()),
        cinv_(cluster_inv.contiguous()),
        crow_(coarse_row.contiguous()),
        cnbr_(coarse_nbr.contiguous()),
        sid_(super_id.contiguous()),
        sinv_(super_inv.contiguous()),
        srow_(super_row.contiguous()),
        snbr_(super_nbr.contiguous())
    {
        auto dev = rest_pos_.device();
        auto fopt = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
        auto iopt = torch::TensorOptions().dtype(torch::kInt32).device(dev);

        int64_t B = num_envs;
        int64_t N = rest_pos_.size(0);
        int64_t C1 = cinv_.size(0);
        int64_t C2 = sinv_.size(0);
        int64_t rp = (N + 63) / 64;

        pos_ = rest_pos_.unsqueeze(0).expand({B, N, 4}).contiguous().clone();
        vel_ = torch::zeros({B, N, 4}, fopt);
        vel_.select(2, 3).copy_(rest_pinned_.unsqueeze(0).expand({B, N}));
        inertial_ = pos_.clone();
        candidate_ = pos_.clone();
        pred_disp_ = torch::zeros({B, N, 4}, fopt);
        grad_ = torch::zeros({B, N, 4}, fopt);
        raw_grad_ = torch::zeros({B, N, 4}, fopt);
        last_grad_ = torch::zeros({B, N, 4}, fopt);
        last_update_ = torch::zeros({B, N, 4}, fopt);
        log_scale_ = torch::full({B, 2, 4}, std::log(1.0e-4f), fopt);
        update_out_ = torch::zeros({B, N, 4}, fopt);
        grip_ = torch::zeros({B, 2, 4}, fopt);
        actions_ = torch::zeros({B, 6}, fopt);
        rewards_ = torch::zeros({B}, fopt);
        grad_acc_ = torch::zeros({B, N, 4}, fopt.dtype(torch::kInt64));

        reduce_stats_ = torch::zeros({B, rp, 4}, fopt);
        h0_ = torch::zeros({B, N, 32}, fopt);
        v_ = torch::zeros({B, N, 32}, fopt);
        dir_ = torch::zeros({B, N, 4}, fopt);
        pool_acc_ = torch::zeros({B, 32}, iopt);
        coarse_acc_ = torch::zeros({B, C1, 32}, iopt);
        coarse_h_ = torch::zeros({B, C1, 32}, fopt);
        coarse_out_ = torch::zeros({B, C1, 32}, fopt);
        super_acc_ = torch::zeros({B, std::max<int64_t>(C2, 1), 32}, iopt);
        super_h_ = torch::zeros({B, std::max<int64_t>(C2, 1), 32}, fopt);
        super_out_ = torch::zeros({B, std::max<int64_t>(C2, 1), 32}, fopt);

        desc_.B = uint32_t(B); desc_.N = uint32_t(N); desc_.F = uint32_t(faces_.size(0));
        desc_.H = uint32_t(hinges_.size(0)); desc_.C1 = uint32_t(C1); desc_.C2 = uint32_t(C2);
        desc_.rp = uint32_t(rp);
        desc_.substeps = uint32_t(substeps); desc_.iterations = uint32_t(iterations);
        desc_.dt = dt / float(substeps);
        desc_.gravity = 9.81f; desc_.damping = 0.45f; desc_.mu = 30.0f; desc_.bulk = 60.0f;
        desc_.stretch_slope = (60.0f * (1.0e-10f - 1.0f) - 30.0f) / 2.0e-10f;
        desc_.floor_y = 0.0f; desc_.safe_r = 0.025f;
        desc_.grip_v0 = uint32_t(grip_v0); desc_.grip_v1 = uint32_t(grip_v1);
        desc_.target_v0 = uint32_t(target_v0); desc_.target_v1 = uint32_t(target_v1);
        desc_.use_level2 = use_level2 ? 1 : 0;
        desc_.use_wmma = 1;

        buf_.weights = reinterpret_cast<const __half*>(w_.data_ptr());
        buf_.faces = reinterpret_cast<const uint4*>(faces_.data_ptr());
        buf_.face_dm = reinterpret_cast<const float4*>(face_dm_.data_ptr());
        buf_.face_area = face_area_.data_ptr<float>();
        buf_.hinges = reinterpret_cast<const uint4*>(hinges_.data_ptr());
        buf_.hinge_w = hinge_w_.data_ptr<float>();
        buf_.csr_row = reinterpret_cast<const uint32_t*>(csr_row_.data_ptr());
        buf_.csr_nbr = reinterpret_cast<const uint32_t*>(csr_nbr_.data_ptr());
        buf_.cluster_id = reinterpret_cast<const uint32_t*>(cid_.data_ptr());
        buf_.cluster_inv = cinv_.data_ptr<float>();
        buf_.coarse_row = reinterpret_cast<const uint32_t*>(crow_.data_ptr());
        buf_.coarse_nbr = reinterpret_cast<const uint32_t*>(cnbr_.data_ptr());
        buf_.super_id = reinterpret_cast<const uint32_t*>(sid_.data_ptr());
        buf_.super_inv = sinv_.data_ptr<float>();
        buf_.super_row = reinterpret_cast<const uint32_t*>(srow_.data_ptr());
        buf_.super_nbr = reinterpret_cast<const uint32_t*>(snbr_.data_ptr());

        buf_.rest_pos = reinterpret_cast<const float4*>(rest_pos_.data_ptr());
        buf_.rest_pinned = rest_pinned_.data_ptr<float>();
        buf_.pos_curr = reinterpret_cast<float4*>(pos_.data_ptr());
        buf_.vel_curr = reinterpret_cast<float4*>(vel_.data_ptr());
        buf_.inertial = reinterpret_cast<float4*>(inertial_.data_ptr());
        buf_.candidate = reinterpret_cast<float4*>(candidate_.data_ptr());
        buf_.pred_disp = reinterpret_cast<float4*>(pred_disp_.data_ptr());
        buf_.grad = reinterpret_cast<float4*>(grad_.data_ptr());
        buf_.raw_grad = reinterpret_cast<float4*>(raw_grad_.data_ptr());
        buf_.last_grad = reinterpret_cast<float4*>(last_grad_.data_ptr());
        buf_.last_update = reinterpret_cast<float4*>(last_update_.data_ptr());
        buf_.log_scale = reinterpret_cast<float4*>(log_scale_.data_ptr());
        buf_.update_out = reinterpret_cast<float4*>(update_out_.data_ptr());
        buf_.gripper_targets = reinterpret_cast<float4*>(grip_.data_ptr());

        buf_.reduce_stats = reinterpret_cast<float4*>(reduce_stats_.data_ptr());
        buf_.h0 = h0_.data_ptr<float>();
        buf_.v_buf = v_.data_ptr<float>();
        buf_.dir = reinterpret_cast<float4*>(dir_.data_ptr());
        buf_.pool_acc = pool_acc_.data_ptr<int32_t>();
        buf_.coarse_acc = coarse_acc_.data_ptr<int32_t>();
        buf_.coarse_h = coarse_h_.data_ptr<float>();
        buf_.coarse_out = coarse_out_.data_ptr<float>();
        buf_.super_acc = super_acc_.data_ptr<int32_t>();
        buf_.super_h = super_h_.data_ptr<float>();
        buf_.super_out = super_out_.data_ptr<float>();
        buf_.actions = actions_.data_ptr<float>();
        buf_.rewards = rewards_.data_ptr<float>();
        buf_.grad_acc = reinterpret_cast<unsigned long long*>(grad_acc_.data_ptr<int64_t>());

        auto all_mask = torch::ones({B}, torch::TensorOptions().dtype(torch::kUInt8).device(dev));
        reset_mask(all_mask);
    }

    ~PyBatchedTinyNedoEnv() {
        if (graph_exec_) cudaGraphExecDestroy(graph_exec_);
    }

    void reset_mask(torch::Tensor mask_u8) {
        auto m = mask_u8.to(pos_.device(), torch::kUInt8).contiguous();
        tinynedo_batched_reset(desc_, buf_, m.data_ptr<uint8_t>(), at::cuda::getCurrentCUDAStream().stream());
    }

    std::tuple<torch::Tensor, torch::Tensor> step(torch::Tensor actions, bool use_graph) {
        actions_.copy_(actions.reshape({int64_t(desc_.B), 6}));
        auto stream = at::cuda::getCurrentCUDAStream().stream();
        if (!use_graph) {
            tinynedo_batched_step_launch(desc_, buf_, stream);
        } else {
            if (!graph_exec_) {
                cudaStream_t cap_s;
                cudaStreamCreate(&cap_s);
                cudaStreamBeginCapture(cap_s, cudaStreamCaptureModeGlobal);
                tinynedo_batched_step_launch(desc_, buf_, cap_s);
                cudaGraph_t graph = nullptr;
                cudaStreamEndCapture(cap_s, &graph);
                cudaGraphInstantiate(&graph_exec_, graph, nullptr, nullptr, 0);
                cudaGraphDestroy(graph);
                cudaStreamDestroy(cap_s);
            }
            cudaGraphLaunch(graph_exec_, stream);
        }
        return {pos_, rewards_};
    }

private:
    torch::Tensor w_, rest_pos_, rest_pinned_, faces_, face_dm_, face_area_, hinges_, hinge_w_;
    torch::Tensor csr_row_, csr_nbr_, cid_, cinv_, crow_, cnbr_, sid_, sinv_, srow_, snbr_;
    torch::Tensor pos_, vel_, inertial_, candidate_, pred_disp_, grad_, raw_grad_, last_grad_, last_update_;
    torch::Tensor log_scale_, update_out_, grip_, actions_, rewards_, grad_acc_;
    torch::Tensor reduce_stats_, h0_, v_, dir_, pool_acc_, coarse_acc_, coarse_h_, coarse_out_, super_acc_, super_h_, super_out_;
    BatchedSimDesc desc_{};
    BatchedBuffers buf_{};
    cudaGraphExec_t graph_exec_ = nullptr;
};

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    py::class_<PyBatchedTinyNedoEnv>(m, "BatchedTinyNedoEnv")
        .def(py::init<int, torch::Tensor, torch::Tensor, torch::Tensor,
                      torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
                      torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
                      torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
                      torch::Tensor, torch::Tensor, torch::Tensor,
                      int, int, int, int, int, int, float, bool>())
        .def("reset_mask", &PyBatchedTinyNedoEnv::reset_mask)
        .def("step", &PyBatchedTinyNedoEnv::step);
}
