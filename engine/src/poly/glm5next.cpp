// src/poly/glm5next.cpp - GLM 5.3 Flash's layers.  The reference for the math is llama.cpp's glm5-next graph.
#include "glm5next.hpp"

#include "mmq.hpp"
#include "runtime.hpp"
#include "strata/poly/kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#if defined(STRATA_POLY_H100)
#include "dsa_h100.hpp"
#include "hibana_opt.hpp"
#include "kda_mma.hpp"
#endif

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace strata::poly {
namespace {

constexpr int kHc = 4, kConv = 4;   // what kernels.cu is written for; checked at load
constexpr int kAttnRows = 32;       // tokens one pass of the sparse attention takes; their keys are 4 MiB a token
constexpr size_t kScoreBytes = size_t(128) << 20;   // a prompt batch's indexer scores at most: 1,024 tokens at 128K
constexpr float kMinWeightSum = 6.103515625e-5f;   // the floor ggml's MoE graph puts under the gate sum

// The model's GGUFs come out of more than one converter.  `name` is what the layout of neurall's llama.cpp fork
// calls a thing, and what this file calls it.  `other` is what the same thing is called in the files made for
// patrickbdevaney's fork (the first, where it differs) and in antirez's (the second).
constexpr Names kTensorNames[] = {
    {"hc_attn_fn.weight", {"hc_attn_fn"}},
    {"hc_attn_scale.weight", {"hc_attn_scale"}},
    {"hc_attn_base.weight", {"hc_attn_base"}},
    {"hc_ffn_fn.weight", {"hc_ffn_fn"}},
    {"hc_ffn_scale.weight", {"hc_ffn_scale"}},
    {"hc_ffn_base.weight", {"hc_ffn_base"}},
    {"indexer_compressor_gate.weight", {"indexer.kpool_gate", "indexer.pool_gate.weight"}},
    {"indexer_compressor_ape.weight", {"indexer.kpool_ape", "indexer.pool_ape.weight"}},
    {"attn_q.weight", {nullptr, "kda_q.weight"}},
    {"attn_k.weight", {nullptr, "kda_k.weight"}},
    {"attn_v.weight", {nullptr, "kda_v.weight"}},
    {"attn_output.weight", {nullptr, "kda_output.weight"}},
    {"ssm_conv1d_q.weight", {nullptr, "kda_q_conv.weight"}},
    {"ssm_conv1d_k.weight", {nullptr, "kda_k_conv.weight"}},
    {"ssm_conv1d_v.weight", {nullptr, "kda_v_conv.weight"}},
    {"ssm_f_a.weight", {nullptr, "kda_f_a.weight"}},
    {"ssm_f_b.weight", {nullptr, "kda_f_b.weight"}},
    {"ssm_g_a.weight", {nullptr, "kda_g_a.weight"}},
    {"ssm_g_b.weight", {nullptr, "kda_g_b.weight"}},
    {"ssm_dt.bias", {nullptr, "kda_dt_bias.weight"}},
    {"ssm_beta.weight", {nullptr, "kda_beta.weight"}},
    {"ssm_a", {nullptr, "kda_a_log.weight"}},
    {"ssm_norm.weight", {nullptr, "kda_o_norm.weight"}},
};
constexpr Names kMetaNames[] = {
    {"kda.gate_lower_bound", {"ssm.gate_lower_bound", "linear_attention.gate_lower_bound"}},
    {"kda.head_dim", {nullptr, "linear_attention.head_dimension"}},
    {"ssm.conv_kernel", {nullptr, "linear_attention.conv_kernel"}},
    {"attention.key_length_mla", {nullptr, "attention.key_length"}},
    {"attention.value_length_mla", {nullptr, "attention.value_length"}},
    {"attention.indexer.kpool", {nullptr, "attention.indexer.pool_size"}},
    {"hyper_connection.count", {"attention.hc.mult"}},
    {"hyper_connection.sinkhorn_iterations", {"attention.hc.sinkhorn_iters"}},
    {"hyper_connection.epsilon", {"attention.hc.eps"}},
    {"swiglu_clamp_exp", {"swiglu_limit"}},   // one limit for every layer, and for the shared expert too
    {"swiglu_clamp_shexp", {"swiglu_limit"}},
};

}  // namespace

const Names* Glm5Next::tensor_alias(const char* name) const { return names_of(kTensorNames, name); }
const Names* Glm5Next::meta_alias(const char* key) const { return names_of(kMetaNames, key); }

void Glm5Next::begin_pass() {
    blocks_.assign(layers_.size(), Block{});
    n_dsa_ = n_kda_ = 0;
    gate_rank_ = 0;
}

void Glm5Next::check_draft_block() {
    if (!blocks_[(size_t) n_layer_].dsa || !layers_[(size_t) n_layer_].moe)
        throw std::runtime_error("the block that guesses ahead is not one this engine runs; --no-draft loads "
                                 "the model without it");
}

int Glm5Next::streams() const { return kHc; }

// The routed experts' sum goes back into the residual streams.
void Glm5Next::layer_tail(Layer&, int, int n) { hc_post(fo_, hcw_, r_, n_embd_, n, st_); }

// The weights a layer's head mixes the streams with are the ones its tail puts the experts' sum back with.
void Glm5Next::shift_rows(ptrdiff_t by) {
    Engine::shift_rows(by);
    hcw_ += by * (kHc + kHc * kHc);
}

// The model's output for `rows` tokens from row `first` of the call: the streams' mean, normed.
void Glm5Next::output_rows(int first, int rows, float* h) {
    hc_mean(r_ + (size_t) first * kHc * n_embd_, cur_, n_embd_, rows, st_);
    rms_norm(cur_, fp(out_norm_), h, n_embd_, rows, rms_eps_, st_);
}

void Glm5Next::load_geometry() {
    load_shape();
    auto find = [&](const char* key) { return meta_in(*gg_, key); };

    n_ff_ = shape_i("feed_forward_length");
    n_head_ = shape_i("attention.head_count");
    // the indexer's LayerNorm; a converter that leaves the key out means the model's own 1e-6
    const MetaValue* norm_eps = find("attention.layer_norm_epsilon");
    norm_eps_ = norm_eps ? (float) norm_eps->f : 1e-6f;
    w_scale_ = shape_f("expert_weights_scale");
    w_norm_ = shape_i("expert_weights_norm") != 0;
    kda_dim_ = shape_i("kda.head_dim");
    kda_lb_ = shape_f("kda.gate_lower_bound");
    q_rank_ = shape_i("attention.q_lora_rank");
    kv_rank_ = shape_i("attention.kv_lora_rank");
    mla_k_ = shape_i("attention.key_length_mla");
    mla_v_ = shape_i("attention.value_length_mla");
    idx_heads_ = shape_i("attention.indexer.head_count");
    idx_dim_ = shape_i("attention.indexer.key_length");
    idx_top_k_ = shape_i("attention.indexer.top_k");
    // tokens to a pool: a key, or else the second axis of a layer's pooling table
    if (const MetaValue* kpool = find("attention.indexer.kpool")) kpool_ = (int) kpool->u;
    for (int il = 0; il < n_layer_ && kpool_ == 0; ++il)
        if (const TensorInfo* ape = tensor(il, "indexer_compressor_ape.weight"))
            kpool_ = ape->shape.size() == 2 ? (int) ape->shape[1] : 0;
    sinkhorn_ = shape_i("hyper_connection.sinkhorn_iterations");
    hc_eps_ = shape_f("hyper_connection.epsilon");
    d_inner_ = n_head_ * kda_dim_;

    auto need = [](bool ok, const char* what) {
        if (!ok) throw std::runtime_error(std::string("unsupported model: ") + what);
    };
    need(shape_i("hyper_connection.count") == kHc, "hyper_connection.count is not 4");
    need(shape_i("ssm.conv_kernel") == kConv, "ssm.conv_kernel is not 4");
    const MetaValue* gating = find("expert_gating_func");   // left out by one converter: the model's sigmoid
    need(!gating || gating->u == 2, "the expert gate is not a sigmoid");
    need(shape_i("expert_shared_count") == 1, "expert_shared_count is not 1");
    need(kda_dim_ > 0 && kda_dim_ % 32 == 0 && kda_dim_ <= 256, "kda.head_dim is not a multiple of 32 up to 256");
    need(idx_dim_ > 0 && idx_dim_ <= 256, "the indexer key is longer than 256");
    need(kpool_ > 1 && idx_top_k_ > 0 && idx_top_k_ % kpool_ == 0, "indexer.top_k is not whole pools");
#if defined(STRATA_POLY_H100)
    if (q8()) need(kv_rank_ > 0 && kv_rank_ % kDsaQ8Block == 0, "kv_lora_rank is not a multiple of 8 for --kv q8_0");
#endif

    clamp_exp_ = clamp_limits(find("swiglu_clamp_exp"), n_layer_);
    clamp_shexp_ = find("swiglu_clamp_shexp") ? clamp_limits(find("swiglu_clamp_shexp"), n_layer_) : clamp_exp_;
    if (draft_) {   // the draft block's limits are in the file the block is in: the model's own may end before it
        const MetaValue* routed = meta_in(*block_, "swiglu_clamp_exp");
        const MetaValue* shared = meta_in(*block_, "swiglu_clamp_shexp");
        clamp_exp_.push_back(clamp_limits(routed, n_layer_ + 1).back());
        clamp_shexp_.push_back(shared ? clamp_limits(shared, n_layer_ + 1).back() : clamp_exp_.back());
    }
#if defined(STRATA_POLY_H100)
    if (const char* v = std::getenv("STRATA_POLY_EXPERT_TILES"); !(v && v[0] == '0'))
        expert_tiles_ = true;
    if (const char* v = std::getenv("STRATA_H100_KERNEL_TABLES"); !(v && v[0] == '0'))
        kernel_tables_ = true;
#endif
}

void Glm5Next::load_layer(int il) {
    Layer& L = layers_[(size_t) il];
    Block& B = blocks_[(size_t) il];
    auto f32 = [&](const char* n, int64_t a, int64_t b = 1) { return upload(tensor(il, n), blk(il, n), a, b, kF32); };
    auto mat = [&](const char* n, int64_t a, int64_t b, Want w = kAnyMat) {
        return upload(tensor(il, n), blk(il, n), a, b, w);
    };
    auto has = [&](const char* n) { return tensor(il, n) != nullptr; };
    // the low rank of a gate's two-matrix projection is the first matrix's row count
    auto rank = [&](const char* n) {
        const TensorInfo* t = tensor(il, n);
        if (!t || t->shape.size() < 2) throw std::runtime_error("the GGUF has no matrix " + blk(il, n));
        return (int64_t) t->shape[1];
    };
    const int n_mix = kHc * (2 + kHc);

    L.attn_norm = f32("attn_norm.weight", n_embd_);
    L.ffn_norm = f32("ffn_norm.weight", n_embd_);
    if (il < n_layer_) {   // the draft block has one residual stream and adds to it
        B.hc_attn_fn = f32("hc_attn_fn.weight", kHc * n_embd_, n_mix);
        B.hc_attn_scale = f32("hc_attn_scale.weight", 3);
        B.hc_attn_base = f32("hc_attn_base.weight", n_mix);
        B.hc_ffn_fn = f32("hc_ffn_fn.weight", kHc * n_embd_, n_mix);
        B.hc_ffn_scale = f32("hc_ffn_scale.weight", 3);
        B.hc_ffn_base = f32("hc_ffn_base.weight", n_mix);
    }

    B.dsa = has("attn_q_a.weight");
#if defined(STRATA_POLY_H100)
    L.fixed = true;   // DSA kernels read device position from at_ (dsa_h100)
#else
    L.fixed = !B.dsa;   // the sparse attention's launches take the position
#endif
    if (B.dsa) {
        B.q_a = mat("attn_q_a.weight", n_embd_, q_rank_);
        B.q_a_norm = f32("attn_q_a_norm.weight", q_rank_);
        B.q_b = mat("attn_q_b.weight", q_rank_, (int64_t) n_head_ * mla_k_);
        B.kv_a = mat("attn_kv_a_mqa.weight", n_embd_, kv_rank_);
        B.kv_a_norm = f32("attn_kv_a_norm.weight", kv_rank_);
        B.k_b = mat("attn_k_b.weight", mla_k_, (int64_t) kv_rank_ * n_head_, kFloatMat);
        B.v_b = mat("attn_v_b.weight", kv_rank_, (int64_t) mla_v_ * n_head_, kFloatMat);
        B.wo = mat("attn_output.weight", (int64_t) n_head_ * mla_v_, n_embd_);
        B.idx_k = mat("indexer.attn_k.weight", n_embd_, idx_dim_);
        B.idx_k_norm = f32("indexer.k_norm.weight", idx_dim_);
        B.idx_k_norm_b = f32("indexer.k_norm.bias", idx_dim_);
        B.idx_q_b = mat("indexer.attn_q_b.weight", q_rank_, (int64_t) idx_dim_ * idx_heads_);
        B.idx_proj = mat("indexer.proj.weight", n_embd_, idx_heads_);
        B.idx_gate = mat("indexer_compressor_gate.weight", n_embd_, idx_dim_);
        B.idx_ape = f32("indexer_compressor_ape.weight", idx_dim_, kpool_);
        ++n_dsa_;
    } else {
        const int64_t fr = rank("ssm_f_a.weight"), gr = rank("ssm_g_a.weight");
        gate_rank_ = std::max<int64_t>({gate_rank_, fr, gr});
        B.wq = mat("attn_q.weight", n_embd_, d_inner_);
        B.wk = mat("attn_k.weight", n_embd_, d_inner_);
        B.wv = mat("attn_v.weight", n_embd_, d_inner_);
        B.wo = mat("attn_output.weight", d_inner_, n_embd_);
        B.conv_q = f32("ssm_conv1d_q.weight", kConv, d_inner_);
        B.conv_k = f32("ssm_conv1d_k.weight", kConv, d_inner_);
        B.conv_v = f32("ssm_conv1d_v.weight", kConv, d_inner_);
        B.f_a = mat("ssm_f_a.weight", n_embd_, fr);
        B.f_b = mat("ssm_f_b.weight", fr, d_inner_);
        B.dt_b = f32("ssm_dt.bias", d_inner_);
        B.beta = mat("ssm_beta.weight", n_embd_, n_head_);
        // kda_step() takes -exp(A_log), which is what one converter stores.  Another stores exp(A_log), and the
        // sign tells those two apart.  The third stores A_log, under a name that says so.
        const TensorInfo* a = tensor(il, "ssm_a");
        float first = -1.f;
        if (a && a->type == kTypeF32 && home(*a).payload(*a) >= sizeof(first))
            std::memcpy(&first, home(*a).data(*a), sizeof(first));
        float (*fix)(float) = nullptr;
        if (a && a->name.find("a_log") != std::string::npos) fix = [](float v) { return -std::exp(v); };
        else if (first > 0.f) fix = [](float v) { return -v; };
        B.a = upload(a, blk(il, "ssm_a"), n_head_, 1, kF32, fix);
        B.g_a = mat("ssm_g_a.weight", n_embd_, gr);
        B.g_b = mat("ssm_g_b.weight", gr, d_inner_);
        B.o_norm = f32("ssm_norm.weight", kda_dim_);
        ++n_kda_;
    }

    if (!has("ffn_gate_inp.weight")) {
        B.ffn_gate = mat("ffn_gate.weight", n_embd_, n_ff_);
        B.ffn_up = mat("ffn_up.weight", n_embd_, n_ff_);
        B.ffn_down = mat("ffn_down.weight", n_ff_, n_embd_);
        return;
    }
    load_moe(il);
    B.probs_b.assign((size_t) n_expert_, 0.f);
    if (const TensorInfo* b = tensor(il, "exp_probs_b.bias")) {
        if (b->type != kTypeF32 || (int64_t) b->elements() != n_expert_)
            throw std::runtime_error(b->name + " is " + shape_of(*b) + ", expected F32 [" +
                                     std::to_string(n_expert_) + "]");
        B.probs_b_dev = upload(b, blk(il, "exp_probs_b.bias"), n_expert_, 1, kF32);
        home(*b).payload(*b);
        std::memcpy(B.probs_b.data(), home(*b).data(*b), (size_t) n_expert_ * sizeof(float));
    }
}

// Per-token buffers hold buf_rows_ tokens, row after row.
void Glm5Next::assign_scratch() {
    const size_t n = (size_t) buf_rows_, d = n * d_inner_;
    mix_ = fbuf(n * (kHc * (2 + kHc) + 1));
    hcw_ = fbuf(n * (kHc + kHc * kHc));
#if defined(STRATA_POLY_H100)
    mix_part_ = fbuf(hibana::hc_mix_scratch_floats(buf_rows_));
#endif

    // A layer is either KDA or DSA, never both: alias KDA and DSA scratch from the same offset.
    const size_t attn_base = scratch_at_;

    proj_ = fbuf(3 * d + (size_t) 3 * d_inner_);
    qkv_ = fbuf(3 * d);
    fa_ = fbuf(n * gate_rank_);
    ga_ = fbuf(n * gate_rank_);
    g1_ = fbuf(d);
    g2_ = fbuf(d);
    beta_ = fbuf(n * n_head_);
    gated_ = fbuf(d);
    const size_t kda_end = scratch_at_;

    scratch_at_ = attn_base;
    t1_ = fbuf(n * q_rank_);
    qr_ = fbuf(n * q_rank_);
    q_ = fbuf(n * n_head_ * mla_k_);
    t2_ = fbuf(n * kv_rank_);
    kv_ = fbuf(n * kv_rank_);
    qabs_ = fbuf(n * n_head_ * kv_rank_);
    kqv_ = fbuf(n * n_head_ * kv_rank_);
    vout_ = fbuf(n * n_head_ * mla_v_);
    ikr_ = fbuf(n * idx_dim_);
    ik_ = fbuf(n * idx_dim_);
    ig_ = fbuf(n * idx_dim_);
    iq_ = fbuf(n * idx_heads_ * idx_dim_);
    iw_ = fbuf(n * idx_heads_);
    const size_t s_rows = std::min<size_t>((size_t) score_rows_, n);
    score_ = fbuf(s_rows * (size_t) score_stride_);
    const size_t keys = (size_t) std::min(opt_.max_context, idx_top_k_ + kpool_ - 1);
#if defined(STRATA_POLY_H100)
    const size_t decode_scratch = dsa_attend_decode_scratch_floats(buf_rows_, n_head_, kv_rank_);
    if (buf_rows_ < kStageRows) {
        akeys_n_ = std::max(decode_scratch, keys * (size_t) kv_rank_);
        akeys_ = fbuf(akeys_n_);
        ascore_n_ = keys * (size_t) n_head_;
        ascore_ = fbuf(ascore_n_);
    } else {
        akeys_n_ = std::max(decode_scratch, std::min(n, (size_t) kAttnRows) * keys * (size_t) kv_rank_);
        akeys_ = fbuf(akeys_n_);
        ascore_n_ = std::min(n, (size_t) kAttnRows) * keys * (size_t) n_head_;
        ascore_ = fbuf(ascore_n_);
    }
#else
    akeys_n_ = std::min(n, (size_t) kAttnRows) * keys * kv_rank_;
    akeys_ = fbuf(akeys_n_);
    ascore_n_ = std::min(n, (size_t) kAttnRows) * keys * n_head_;
    ascore_ = fbuf(ascore_n_);
#endif
    scratch_at_ = std::max(kda_end, scratch_at_);
}

size_t Glm5Next::recurrent_floats() const {
    return size_t(n_kda_) * (size_t(3) * d_inner_ * (kConv - 1) + size_t(n_head_) * kda_dim_ * kda_dim_);
}

int Glm5Next::widest() const {
    return std::max({d_inner_, n_head_ * mla_v_, n_head_ * mla_k_, q_rank_, kv_rank_, (int) gate_rank_});
}

#if defined(STRATA_POLY_H100)
size_t Glm5Next::bf16_act_cols() const {
    return std::max<size_t>({(size_t) n_embd_, (size_t) widest(),
                             (size_t) n_head_ * (size_t) kv_rank_,
                             (size_t) n_head_ * (size_t) mla_k_});
}
#endif

// The sparse layers' caches, and each recurrent layer's convolution and delta-rule state in state_.
//
// A call writes the indexer rows of [pos, pos + n), n <= rows_, and the next call starts after pos unless a state
// is loaded (load_extra()), so a ring of rows_ + kpool rows holds the rows of the pool the next call fills.
void Glm5Next::alloc_caches() {
    const size_t conv_n = size_t(3) * d_inner_ * (kConv - 1), s_n = size_t(n_head_) * kda_dim_ * kda_dim_;
    ring_ = rows_ + kpool_;
    const size_t ring_n = (size_t) ring_ * 2 * idx_dim_;
    float* ring = (float*) seq_alloc(n_dsa_ * ring_n * sizeof(float), "the indexer cache");
    float* st = state_;
    for (int il = 0; il < (int) blocks_.size(); ++il) {
        Block& B = blocks_[(size_t) il];
        if (!runs(il)) continue;
        if (B.dsa) {
#if defined(STRATA_POLY_H100)
            if (q8()) {
                B.lat_q8 = (int8_t*) kv_alloc((size_t) kv_rank_, 1);
                B.lat_scale = (uint16_t*) kv_alloc((size_t) (kv_rank_ / kDsaQ8Block) * sizeof(uint16_t), 1);
            } else {
                B.lat = (uint16_t*) kv_alloc((size_t) kv_rank_ * sizeof(uint16_t), 1);
            }
            B.pool = (uint16_t*) kv_alloc((size_t) idx_dim_ * sizeof(uint16_t), kpool_);
#else
            B.lat = (uint16_t*) kv_alloc((size_t) kv_rank_ * sizeof(uint16_t), 1);
            B.pool = (float*) kv_alloc((size_t) idx_dim_ * sizeof(float), kpool_);
#endif
            B.ring = ring;
            ring += ring_n;
        } else {
            B.conv = st;
            st += conv_n;
            B.s = st;
            st += s_n;
        }
    }

#if defined(STRATA_POLY_H100)
    score_stride_ = ((opt_.max_context / kpool_ + 1) + 3) & ~3;
#else
    score_stride_ = opt_.max_context / kpool_ + 1;
#endif
    score_rows_ = (int) std::clamp<size_t>(kScoreBytes / (score_stride_ * sizeof(float)), 1, (size_t) rows_);
    sel_stride_ = idx_top_k_ + kpool_;
    const size_t n = (size_t) rows_;
    if (!sel_) sel_ = (int32_t*) dmalloc(n * sel_stride_ * sizeof(int32_t), "scratch");
#if defined(STRATA_POLY_H100)
    dsa_h100_init();
    if (whole_pdl()) hibana::set_pdl_enabled(true);
#endif
}

// A sparse layer's part of a state: its indexer rows of the pool the position is in, which the ring no longer
// has when the sequence comes back to that position.  kpool - 1 rows each, behind the recurrent state.
size_t Glm5Next::extra_bytes() const { return (size_t) n_dsa_ * (kpool_ - 1) * 2 * idx_dim_ * sizeof(float); }

void Glm5Next::load_extra(const uint8_t* src, int64_t pos) {
    const size_t row = size_t(2) * idx_dim_ * sizeof(float);
    for (const Block& B : blocks_) {
        if (!B.dsa) continue;
        for (int64_t p = pos - pos % kpool_; p < pos; ++p)
            ck(cudaMemcpy(B.ring + (size_t) (p % ring_) * 2 * idx_dim_, src + (size_t) (p % kpool_) * row, row,
                          cudaMemcpyHostToDevice),
               "load state");
        src += (size_t) (kpool_ - 1) * row;
    }
}

// A recurrent layer's convolution and delta-rule state lie one behind the other in state_ (alloc_caches()).
void Glm5Next::save_layer(int il, int64_t pos, uint8_t* dst) {
    const Block& B = blocks_[(size_t) il];
    if (B.dsa) {
        const size_t row = size_t(2) * idx_dim_ * sizeof(float), part = (size_t) (kpool_ - 1) * row;
        dst += state_n_ * sizeof(float);
        for (int j = 0; j < il; ++j) dst += blocks_[(size_t) j].dsa ? part : 0;
        std::memset(dst, 0, part);
        for (int64_t p = pos - pos % kpool_; p < pos; ++p)
            ck(cudaMemcpyAsync(dst + (size_t) (p % kpool_) * row, B.ring + (size_t) (p % ring_) * 2 * idx_dim_, row,
                               cudaMemcpyDeviceToHost, cs(st_)),
               "save state");
        return;
    }
    const size_t n = size_t(3) * d_inner_ * (kConv - 1) + size_t(n_head_) * kda_dim_ * kda_dim_;
    ck(cudaMemcpyAsync(dst + (size_t) (B.conv - state_) * sizeof(float), B.conv, n * sizeof(float),
                       cudaMemcpyDeviceToHost, cs(st_)),
       "save state");
}

// A row: the latent the attention reads, and room for a pool's key, which the row that ends the pool has.
// Under --kv q8_0, the latent is split-planar Q8_B8: kv_rank int8 codes + (kv_rank / 8) fp16 scales.
size_t Glm5Next::card_row_bytes() const {
#if defined(STRATA_POLY_H100)
    const size_t lat = q8()
        ? (size_t) kv_rank_ + (size_t) (kv_rank_ / kDsaQ8Block) * sizeof(uint16_t)
        : (size_t) kv_rank_ * sizeof(uint16_t);
#else
    const size_t lat = (size_t) kv_rank_ * sizeof(uint16_t);
#endif
    return (size_t) n_dsa_ * (lat + (size_t) idx_dim_ * sizeof(float));
}

#if defined(STRATA_POLY_H100)
namespace {
inline float f16_bits_to_f32(uint16_t h) {
    const uint32_t s = uint32_t(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1fu;
    uint32_t m = h & 0x3ffu;
    uint32_t f = 0;
    if (e == 0) {
        if (m == 0) f = s;
        else {
            e = 127 - 14;
            while ((m & 0x400u) == 0) { m <<= 1; --e; }
            m &= 0x3ffu;
            f = s | (e << 23) | (m << 13);
        }
    } else if (e == 31) {
        f = s | 0x7f800000u | (m << 13);
    } else {
        f = s | ((e + (127 - 15)) << 23) | (m << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}
inline uint16_t f32_to_f16_bits(float v) {
    uint32_t f;
    std::memcpy(&f, &v, sizeof(f));
    const uint32_t s = (f >> 16) & 0x8000u;
    int32_t e = int32_t((f >> 23) & 0xffu) - 127 + 15;
    uint32_t m = f & 0x7fffffu;
    if (e <= 0) {
        if (e < -10) return uint16_t(s);
        m = (m | 0x800000u) >> (1 - e);
        return uint16_t(s | ((m + 0x1000u) >> 13));
    }
    if (e >= 31) return uint16_t(s | 0x7c00u | (m ? 0x200u : 0u));
    return uint16_t(s | (uint32_t(e) << 10) | ((m + 0x1000u) >> 13));
}
}  // namespace
#endif

void Glm5Next::save_card_rows(int64_t first, int64_t n, uint8_t* dst) {
    if (first < 0 || n < 0 || first + n > opt_.max_context)
        throw std::logic_error("save_rows: the rows are outside the context");
    ck(cudaStreamSynchronize(cs(st_)), "save rows");
    const size_t lat = (size_t) kv_rank_ * sizeof(uint16_t), key = (size_t) idx_dim_ * sizeof(float);
#if defined(STRATA_POLY_H100)
    const size_t q8_row = (size_t) kv_rank_;
    const size_t sc_row = (size_t) (kv_rank_ / kDsaQ8Block) * sizeof(uint16_t);
#endif
    const size_t at = (size_t) first, rows = (size_t) n;
    const int64_t p0 = first / kpool_, p1 = (first + n) / kpool_;   // the pools that end in these rows
    for (const Block& B : blocks_) {
        if (!B.dsa || rows == 0) continue;
#if defined(STRATA_POLY_H100)
        if (q8()) {
            ck(cudaMemcpy(dst, (const uint8_t*) B.lat_q8 + at * q8_row, rows * q8_row, cudaMemcpyDeviceToHost), "save rows");
            dst += rows * q8_row;
            ck(cudaMemcpy(dst, (const uint8_t*) B.lat_scale + at * sc_row, rows * sc_row, cudaMemcpyDeviceToHost), "save rows");
            dst += rows * sc_row;
        } else {
            ck(cudaMemcpy(dst, (const uint8_t*) B.lat + at * lat, rows * lat, cudaMemcpyDeviceToHost), "save rows");
            dst += rows * lat;
        }
#else
        ck(cudaMemcpy(dst, (const uint8_t*) B.lat + at * lat, rows * lat, cudaMemcpyDeviceToHost), "save rows");
        dst += rows * lat;
#endif
        std::memset(dst, 0, rows * key);
        if (p1 > p0) {
#if defined(STRATA_POLY_H100)
            const size_t np = (size_t) (p1 - p0);
            std::vector<uint16_t> tmp(np * (size_t) idx_dim_);
            ck(cudaMemcpy(tmp.data(), B.pool + (size_t) p0 * idx_dim_, tmp.size() * sizeof(uint16_t),
                          cudaMemcpyDeviceToHost),
               "save rows");
            for (size_t k = 0; k < np; ++k) {
                float* out = reinterpret_cast<float*>(
                    dst + (size_t) ((p0 + (int64_t) k) * kpool_ + kpool_ - 1 - first) * key);
                const uint16_t* in = tmp.data() + k * (size_t) idx_dim_;
                for (int d = 0; d < idx_dim_; ++d) out[d] = f16_bits_to_f32(in[d]);
            }
#else
            ck(cudaMemcpy2D(dst + (size_t) (p0 * kpool_ + kpool_ - 1 - first) * key, kpool_ * key,
                            B.pool + (size_t) p0 * idx_dim_, key, key, (size_t) (p1 - p0), cudaMemcpyDeviceToHost),
               "save rows");
#endif
        }
        dst += rows * key;
    }
}

void Glm5Next::load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
    if (from < 0 || first < from || n < 0 || first + n > from + count || first + n > opt_.max_context)
        throw std::logic_error("load_rows: the rows are outside what was saved");
    cover(first + n);
    ck(cudaStreamSynchronize(cs(st_)), "load rows");
    const size_t lat = (size_t) kv_rank_ * sizeof(uint16_t), key = (size_t) idx_dim_ * sizeof(float);
#if defined(STRATA_POLY_H100)
    const size_t q8_row = (size_t) kv_rank_;
    const size_t sc_row = (size_t) (kv_rank_ / kDsaQ8Block) * sizeof(uint16_t);
#endif
    const size_t at = (size_t) first, rows = (size_t) n, skip = (size_t) (first - from), all = (size_t) count;
    const int64_t p0 = first / kpool_, p1 = (first + n) / kpool_;
    for (const Block& B : blocks_) {
        if (!B.dsa || rows == 0) continue;
#if defined(STRATA_POLY_H100)
        if (q8()) {
            ck(cudaMemcpy((uint8_t*) B.lat_q8 + at * q8_row, src + skip * q8_row, rows * q8_row, cudaMemcpyHostToDevice), "load rows");
            src += all * q8_row;
            ck(cudaMemcpy((uint8_t*) B.lat_scale + at * sc_row, src + skip * sc_row, rows * sc_row, cudaMemcpyHostToDevice), "load rows");
            src += all * sc_row;
        } else {
            ck(cudaMemcpy((uint8_t*) B.lat + at * lat, src + skip * lat, rows * lat, cudaMemcpyHostToDevice), "load rows");
            src += all * lat;
        }
#else
        ck(cudaMemcpy((uint8_t*) B.lat + at * lat, src + skip * lat, rows * lat, cudaMemcpyHostToDevice), "load rows");
        src += all * lat;
#endif
        if (p1 > p0) {
#if defined(STRATA_POLY_H100)
            const size_t np = (size_t) (p1 - p0);
            std::vector<uint16_t> tmp(np * (size_t) idx_dim_);
            for (size_t k = 0; k < np; ++k) {
                const float* in = reinterpret_cast<const float*>(
                    src + (size_t) ((p0 + (int64_t) k) * kpool_ + kpool_ - 1 - from) * key);
                uint16_t* out = tmp.data() + k * (size_t) idx_dim_;
                for (int d = 0; d < idx_dim_; ++d) out[d] = f32_to_f16_bits(in[d]);
            }
            ck(cudaMemcpy(B.pool + (size_t) p0 * idx_dim_, tmp.data(), tmp.size() * sizeof(uint16_t),
                          cudaMemcpyHostToDevice),
               "load rows");
#else
            ck(cudaMemcpy2D(B.pool + (size_t) p0 * idx_dim_, key,
                            src + (size_t) (p0 * kpool_ + kpool_ - 1 - from) * key, kpool_ * key, key,
                            (size_t) (p1 - p0), cudaMemcpyHostToDevice),
               "load rows");
#endif
        }
        src += all * key;
    }
}

// Its kernels take a count where the delta net's take a bit a token: they leave the state after a call's first
// tokens.  A window of this model has a place for each of its tokens (snaps_spread()), so the bits are those.
void Glm5Next::kda(Block& B, int n) {
    const size_t d = (size_t) n * d_inner_;
    bool batched_qkv = false;
#if defined(STRATA_POLY_H100)
    if (!rows_of_ && n < kStageRows && xq_ && B.wq.scale == 1.f && B.wk.scale == 1.f && B.wv.scale == 1.f) {
        kernels::NativeMmvqMany m{};
        m.count = 3;
        m.w[0] = B.wq.p; m.x_q8_1[0] = xq_; m.y[0] = proj_;         m.n_out[0] = d_inner_;
        m.w[1] = B.wk.p; m.x_q8_1[1] = xq_; m.y[1] = proj_ + d;     m.n_out[1] = d_inner_;
        m.w[2] = B.wv.p; m.x_q8_1[2] = xq_; m.y[2] = proj_ + 2 * d; m.n_out[2] = d_inner_;
        const int types[3] = {(int) B.wq.type, (int) B.wk.type, (int) B.wv.type};
        if (n == 1) {
            if (B.wq.type == B.wk.type && B.wq.type == B.wv.type &&
                kernels::native_mmvq_many_fits((int) B.wq.type, m, n_embd_)) {
                kernels::native_mmvq_many((int) B.wq.type, m, n_embd_, st_);
                batched_qkv = true;
            } else if (kernels::native_mmvq_mixed_fits(types, m, n_embd_)) {
                batched_qkv = kernels::native_mmvq_mixed(types, m, n_embd_, st_);
            }
        } else if (n <= 8) {
            static const bool qkv_tc = [] {
                const char* v = std::getenv("STRATA_H100_QKV_TC");
                return !v || v[0] != '0';
            }();
            // For Q8_0 (type 8) QKV at n >= 3 on H100, dense_i8_tc_q8_0_pipe_kernel (INT8 TC, 2.82 TB/s) beats dp4a MMVQ.
            const bool use_tc = qkv_tc && n >= 3 && B.wq.type == 8u && B.wk.type == 8u && B.wv.type == 8u;
            if (!use_tc && kernels::native_mmvq_mixed_rows_fits(types, m, n_embd_, n)) {
                batched_qkv = kernels::native_mmvq_mixed_rows(types, m, n_embd_, n, st_);
            }
            if (!batched_qkv) {
                lin_pair(B.wq, B.wk, xn_, proj_, proj_ + d, n, xq_);
                lin(B.wv, xn_, proj_ + 2 * d, n, xq_);
                batched_qkv = true;
            }
        }
    }
#endif
    bool xn_in_mqx_bf16 = false;
#if defined(STRATA_POLY_H100)
    if (!batched_qkv && !rows_of_ && can_dense_bf16(B.wq, xn_, proj_, n) &&
        can_dense_bf16(B.wk, xn_, proj_ + d, n) && can_dense_bf16(B.wv, xn_, proj_ + 2 * d, n)) {
        uint16_t* x_bf = static_cast<uint16_t*>(mqx_);
        uint16_t* w_bf = reinterpret_cast<uint16_t*>(gu_);
        hibana::f32_to_bf16_vec4(xn_, x_bf, (size_t) n * (size_t) n_embd_, st_);
        hibana::gemm_q8_0_bf16_tc(blas_, B.wq.p, xn_, x_bf, w_bf, proj_, n_embd_, d_inner_, n, st_, true);
        if (B.wq.scale != 1.0f) axpy(proj_, B.wq.scale, proj_, n * d_inner_, false, st_);
        hibana::gemm_q8_0_bf16_tc(blas_, B.wk.p, xn_, x_bf, w_bf, proj_ + d, n_embd_, d_inner_, n, st_, true);
        if (B.wk.scale != 1.0f) axpy(proj_ + d, B.wk.scale, proj_ + d, n * d_inner_, false, st_);
        hibana::gemm_q8_0_bf16_tc(blas_, B.wv.p, xn_, x_bf, w_bf, proj_ + 2 * d, n_embd_, d_inner_, n, st_, true);
        if (B.wv.scale != 1.0f) axpy(proj_ + 2 * d, B.wv.scale, proj_ + 2 * d, n * d_inner_, false, st_);
        batched_qkv = true;
        xn_in_mqx_bf16 = true;
    }
#endif
    if (!batched_qkv) {
        lin(B.wq, xn_, proj_, n, xq_);
        lin(B.wk, xn_, proj_ + d, n, xq_);
        lin(B.wv, xn_, proj_ + 2 * d, n, xq_);
    }
    if (rows_of_) {
        // step(): the products for all rows at once, and each row's convolution and step in its own sequence's
        // state.  The kernels take a row's q, k and v side by side, so they are copied together past the rows'.
        lin(B.f_a, xn_, fa_, n, xq_);
        lin(B.f_b, fa_, g1_, n);
        add_bias(fp(B.dt_b), g1_, d_inner_, n, st_);
        lin(B.beta, xn_, beta_, n, xq_);
        lin(B.g_a, xn_, ga_, n, xq_);
        lin(B.g_b, ga_, g2_, n);
        float* one = proj_ + 3 * d;
        const size_t row = (size_t) d_inner_;
        for (int i = 0; i < n; ++i) {
            const int s = rows_of_[i].seq;
            for (int p = 0; p < 3; ++p)
                ck(cudaMemcpyAsync(one + p * row, proj_ + p * d + i * row, row * sizeof(float), cudaMemcpyDeviceToDevice,
                                   cs(st_)),
                   "kda rows");
            float* out = qkv_ + 3 * i * row;
#if defined(STRATA_POLY_H100)
            float* const csnap = rows_of_[i].snap ? rows_of_[i].snap + (B.conv - state_) : nullptr;
            float* const ssnap = rows_of_[i].snap ? rows_of_[i].snap + (B.s - state_) : nullptr;
            kda_conv_decode_h100(one, seq_state(s, B.conv), fp(B.conv_q), fp(B.conv_k), fp(B.conv_v), out, d_inner_, 1,
                                 st_, csnap, rec_n_, csnap ? 1ull : 0ull);
            if (!kda_step_h100(out, g1_ + i * row, fp(B.a), beta_ + (size_t) i * n_head_, seq_state(s, B.s),
                               g2_ + i * row, fp(B.o_norm), gated_ + i * row, kda_dim_, n_head_, 1, kda_lb_, rms_eps_,
                               st_, ssnap, rec_n_, ssnap ? 1ull : 0ull)) {
                kda_step(out, g1_ + i * row, fp(B.a), beta_ + (size_t) i * n_head_, seq_state(s, B.s), g2_ + i * row,
                         fp(B.o_norm), gated_ + i * row, kda_dim_, n_head_, 1, kda_lb_, rms_eps_, st_);
            }
#else
            kda_conv(one, seq_state(s, B.conv), fp(B.conv_q), fp(B.conv_k), fp(B.conv_v), out, d_inner_, 1, st_);
            kda_step(out, g1_ + i * row, fp(B.a), beta_ + (size_t) i * n_head_, seq_state(s, B.s), g2_ + i * row,
                     fp(B.o_norm), gated_ + i * row, kda_dim_, n_head_, 1, kda_lb_, rms_eps_, st_);
#endif
        }
        lin(B.wo, gated_, ao_, n);
        return;
    }
#if defined(STRATA_POLY_H100)
    kda_conv_decode_h100(proj_, B.conv, fp(B.conv_q), fp(B.conv_k), fp(B.conv_v), qkv_, d_inner_, n, st_,
                         snap_bits_ ? snap_at_ + (B.conv - state_) : nullptr, rec_n_, (uint64_t) snap_bits_);
#else
    kda_conv(proj_, B.conv, fp(B.conv_q), fp(B.conv_k), fp(B.conv_v), qkv_, d_inner_, n, st_,
             snap_bits_ ? snap_at_ + (B.conv - state_) : nullptr, rec_n_, std::popcount(snap_bits_));
#endif

#if defined(STRATA_POLY_H100)
    // Fuse f_a + g_a + beta (1 launch) and f_b+dt_b + g_b (1 launch): cuts 4 launches/layer x 34 = 136/window!
    if (n >= 1 && n <= 8 && B.f_a.type == 30u && B.f_b.type == 30u && B.g_a.type == 30u &&
        B.g_b.type == 30u && B.beta.type == 30u && (n_embd_ % 8 == 0) &&
        (B.f_a.n_out % 8 == 0) && (B.g_a.n_out % 8 == 0) &&
        B.f_a.scale == 1.f && B.f_b.scale == 1.f && B.g_a.scale == 1.f && B.g_b.scale == 1.f && B.beta.scale == 1.f) {
        hibana::kda_gates_a_bf16_h100(B.f_a.p, B.g_a.p, B.beta.p, xn_, fa_, ga_, beta_,
                                      n_embd_, (int) B.f_a.n_out, (int) B.g_a.n_out, n_head_, n, st_);
        hibana::kda_gates_b_bf16_h100(B.f_b.p, fp(B.dt_b), fa_, B.g_b.p, ga_, g1_, g2_,
                                      (int) B.f_a.n_out, (int) B.g_a.n_out, d_inner_, n, st_);
    } else
#endif
    {
#if defined(STRATA_POLY_H100)
        if (xn_in_mqx_bf16 && B.f_a.type == kTypeBF16 && B.g_a.type == kTypeBF16 && B.beta.type == kTypeBF16 &&
            B.f_a.scale == 1.f && B.g_a.scale == 1.f && B.beta.scale == 1.f) {
            uint16_t* x_bf = static_cast<uint16_t*>(mqx_);
            hibana::gemm_bf16_tc(blas_, (const uint16_t*) B.f_a.p, xn_, x_bf, fa_, B.f_a.n_in, B.f_a.n_out,
                                 B.f_a.n_out, n, st_, true);
            hibana::gemm_bf16_tc(blas_, (const uint16_t*) B.beta.p, xn_, x_bf, beta_, B.beta.n_in, B.beta.n_out,
                                 B.beta.n_out, n, st_, true);
            hibana::gemm_bf16_tc(blas_, (const uint16_t*) B.g_a.p, xn_, x_bf, ga_, B.g_a.n_in, B.g_a.n_out,
                                 B.g_a.n_out, n, st_, true);
            lin(B.f_b, fa_, g1_, n);
            add_bias(fp(B.dt_b), g1_, d_inner_, n, st_);
            lin(B.g_b, ga_, g2_, n);
        } else
#endif
        {
            lin(B.f_a, xn_, fa_, n, xq_);
            lin(B.f_b, fa_, g1_, n);
            add_bias(fp(B.dt_b), g1_, d_inner_, n, st_);
            lin(B.beta, xn_, beta_, n, xq_);
            lin(B.g_a, xn_, ga_, n, xq_);
            lin(B.g_b, ga_, g2_, n);
        }
    }
#if defined(STRATA_POLY_H100)
    if (pf_lp_.active) pf_lp_mark(pf_lp_.attn_proj_ms);
    if (!kda_step_h100(qkv_, g1_, fp(B.a), beta_, B.s, g2_, fp(B.o_norm), gated_, kda_dim_, n_head_, n, kda_lb_,
                       rms_eps_, st_, snap_bits_ ? snap_at_ + (B.s - state_) : nullptr, rec_n_,
                       (uint64_t) snap_bits_)) {
        kda_step(qkv_, g1_, fp(B.a), beta_, B.s, g2_, fp(B.o_norm), gated_, kda_dim_, n_head_, n, kda_lb_, rms_eps_,
                 st_, snap_bits_ ? snap_at_ + (B.s - state_) : nullptr, rec_n_, std::popcount(snap_bits_));
    }
    if (pf_lp_.active) pf_lp_mark(pf_lp_.attn_core_ms);
#else
    kda_step(qkv_, g1_, fp(B.a), beta_, B.s, g2_, fp(B.o_norm), gated_, kda_dim_, n_head_, n, kda_lb_, rms_eps_,
             st_, snap_bits_ ? snap_at_ + (B.s - state_) : nullptr, rec_n_, std::popcount(snap_bits_));
#endif
    lin(B.wo, gated_, ao_, n);
#if defined(STRATA_POLY_H100)
    if (pf_lp_.active) pf_lp_mark(pf_lp_.attn_out_ms);
#endif
}

#if defined(STRATA_POLY_H100)
void Glm5Next::dsa_store_at(Block& B, int n) {
    lin(B.kv_a, xn_, t2_, n, xq_);
    rms_norm(t2_, fp(B.kv_a_norm), kv_, kv_rank_, n, rms_eps_, st_);
    if (q8()) store_q8_lat_at(kv_, B.lat_q8, B.lat_scale, kv_rank_, at_, n, st_);
    else store_f16_at(kv_, B.lat, kv_rank_, at_, n, 0, st_);

    lin(B.idx_k, xn_, ikr_, n, xq_);
    layer_norm(ikr_, fp(B.idx_k_norm), fp(B.idx_k_norm_b), ik_, idx_dim_, n, norm_eps_, st_);
    lin(B.idx_gate, xn_, ig_, n, xq_);
    idx_store_at(ik_, ig_, B.ring, ring_, idx_dim_, at_, n, st_);
    idx_pool_at_f16(B.ring, ring_, B.pool, fp(B.idx_ape), idx_dim_, kpool_, at_, n, st_);
}

void Glm5Next::dsa_select_at(Block& B, int n) {
    const int n_top = idx_top_k_ / kpool_;
    lin(B.idx_q_b, qr_, iq_, n);
    lin(B.idx_proj, xn_, iw_, n, xq_);
    idx_score_at_f16(iq_, iw_, B.pool, score_, score_stride_, idx_dim_, idx_heads_, kpool_, idx_top_k_, at_, n, st_);
    idx_select_at(score_, score_stride_, sel_, sel_stride_, n_top, kpool_, at_, n, st_,
                  akeys_, akeys_n_ * sizeof(float));
}
#endif

// For the n tokens from row `first` of a call whose first token is at `at`: the n_top pools with the highest
// indexer score, expanded to their rows, then the tail that is in no pool yet.  It only runs past top_k tokens.
void Glm5Next::dsa_select(Block& B, int64_t at, int first, int n) {
    const int64_t pos = at + first;
    const int n_top = idx_top_k_ / kpool_;
    lin(B.idx_q_b, qr_ + (size_t) first * q_rank_, iq_, n);
    lin(B.idx_proj, xn_ + (size_t) first * n_embd_, iw_, n,
        (n >= kStageRows || !xq_ || xq_stale_) ? nullptr
                                               : (const uint8_t*) xq_ + (size_t) first * kernels::native_q8_1_bytes(n_embd_));
#if defined(STRATA_POLY_H100)
    if (pf_lp_.active) pf_lp_mark(pf_lp_.attn_idx_q_ms);
    // Dynamic score_stride sized to current context (instead of full 1M max_context pitch):
    // packs 16x more rows per chunk at 64K (2048 vs 128) -> 1.40x faster indexer, 100% bit-exact!
    const size_t score_cap = std::min<size_t>((size_t) score_rows_, (size_t) buf_rows_) * (size_t) score_stride_;
    const int64_t dyn_s = (((pos + n) / kpool_ + 1) + 3) & ~int64_t(3);
    const int eff_stride = (int) std::clamp<int64_t>(dyn_s, 4, (int64_t) score_stride_);
    const int eff_rows = (int) std::clamp<size_t>(score_cap / (size_t) eff_stride, 1, (size_t) n);
#endif
    // A prompt batch's scores are products through cuBLAS, with the attention's scratch for them.  A few tokens
    // take the kernel that gives a token the same bits in any company.  At a long context score_ has room for
    // only some of a batch's tokens, and they take turns.
    for (int t = 0, c = 0; t < n; t += c) {
#if defined(STRATA_POLY_H100)
        c = std::min(eff_rows, n - t);
        const float *q = iq_ + (size_t) t * idx_heads_ * idx_dim_, *w = iw_ + (size_t) t * idx_heads_;
        idx_score_batch_h100_f16(blas_, q, w, B.pool, score_, eff_stride, idx_dim_, idx_heads_, kpool_, pos + t, c,
                                 akeys_, akeys_n_, st_);
        if (pf_lp_.active) pf_lp_mark(pf_lp_.attn_idx_sc_ms);
        idx_select_pos(score_, eff_stride, sel_ + (size_t) t * sel_stride_, sel_stride_, n_top, kpool_,
                       pos + t, c, st_);
        if (pf_lp_.active) pf_lp_mark(pf_lp_.attn_idx_sel_ms);
#else
        c = std::min(score_rows_, n - t);
        const float *q = iq_ + (size_t) t * idx_heads_ * idx_dim_, *w = iw_ + (size_t) t * idx_heads_;
        if (n >= kStageRows)
            idx_score_batch(blas_, q, w, B.pool, score_, score_stride_, idx_dim_, idx_heads_, kpool_, pos + t, c,
                            akeys_, akeys_n_, st_);
        else
            idx_score(q, w, B.pool, score_, score_stride_, idx_dim_, idx_heads_, kpool_, pos + t, c, st_);
        idx_select(score_, score_stride_, sel_ + (size_t) t * sel_stride_, sel_stride_, n_top, kpool_, pos + t, c,
                   st_);
#endif
    }
}

// The rows n tokens from position `pos` leave in a sparse-attention layer's caches: the latent the attention
// reads, the indexer's key and gate, and the keys of the pools they fill.  xn_ and xq_ hold the layer's input.
void Glm5Next::dsa_store(Block& B, int64_t pos, int n) {
#if defined(STRATA_POLY_H100)
    if (n < kStageRows) {
        if (!recording_) {
            const long long p = (long long) pos;
            ck(cudaMemcpyAsync(at_, &p, sizeof(long long), cudaMemcpyHostToDevice, cs(st_)), "dsa store pos");
        }
        dsa_store_at(B, n);
        return;
    }
#endif
    lin(B.kv_a, xn_, t2_, n, xq_);
    rms_norm(t2_, fp(B.kv_a_norm), kv_, kv_rank_, n, rms_eps_, st_);
#if defined(STRATA_POLY_H100)
    if (q8()) store_q8_lat(kv_, B.lat_q8, B.lat_scale, kv_rank_, pos, n, st_);
    else store_f16(kv_, B.lat, kv_rank_, pos, n, st_);
#else
    store_f16(kv_, B.lat, kv_rank_, pos, n, st_);
#endif

    lin(B.idx_k, xn_, ikr_, n, xq_);
    layer_norm(ikr_, fp(B.idx_k_norm), fp(B.idx_k_norm_b), ik_, idx_dim_, n, norm_eps_, st_);
    lin(B.idx_gate, xn_, ig_, n, xq_);
    idx_store(ik_, ig_, B.ring, ring_, idx_dim_, pos, n, st_);
#if defined(STRATA_POLY_H100)
    idx_pool_f16(B.ring, ring_, B.pool, fp(B.idx_ape), idx_dim_, kpool_, pos, n, st_);
#else
    idx_pool(B.ring, ring_, B.pool, fp(B.idx_ape), idx_dim_, kpool_, pos, n, st_);
#endif
}

void Glm5Next::dsa(Block& B, int64_t pos, int n) {
    if (rows_of_) {
        // step(): a row at a time, the whole layer, with the row's sequence's latents, pools and ring
        const Row* rows = std::exchange(rows_of_, nullptr);
        float *const xn = xn_, *const ao = ao_;
        void* const xq = xq_;
        long long* const at0 = at_;
        const size_t q8 = kernels::native_q8_1_bytes(n_embd_);
        for (int i = 0; i < n; ++i) {
            const int s = rows[i].seq;
            Block one = B;
#if defined(STRATA_POLY_H100)
            if (this->q8()) {
                one.lat_q8 = (int8_t*) seq_buf(s, B.lat_q8);
                one.lat_scale = (uint16_t*) seq_buf(s, B.lat_scale);
            } else {
                one.lat = (uint16_t*) seq_buf(s, B.lat);
            }
            one.pool = (uint16_t*) seq_buf(s, B.pool);
#else
            one.lat = (uint16_t*) seq_buf(s, B.lat);
            one.pool = (float*) seq_buf(s, B.pool);
#endif
            one.ring = (float*) seq_buf(s, B.ring);
            xn_ = xn + (size_t) i * n_embd_;
            xq_ = (uint8_t*) xq + (size_t) i * q8;
            ao_ = ao + (size_t) i * n_embd_;
            at_ = at0 + 2 * i;
            dsa(one, rows[i].pos, 1);
        }
        at_ = at0;
        xn_ = xn;
        xq_ = xq;
        ao_ = ao;
        rows_of_ = rows;
        return;
    }
    lin(B.q_a, xn_, t1_, n, xq_);
    rms_norm(t1_, fp(B.q_a_norm), qr_, q_rank_, n, rms_eps_, st_);
    lin(B.q_b, qr_, q_, n);
    lin(B.k_b, q_, qabs_, n, nullptr, kv_rank_);   // the key projection, absorbed into the query: per head

#if defined(STRATA_POLY_H100)
    if (n < kStageRows) {
        if (!recording_) {
            const long long p = (long long) pos;
            ck(cudaMemcpyAsync(at_, &p, sizeof(long long), cudaMemcpyHostToDevice, cs(st_)), "dsa pos");
        }
        dsa_store_at(B, n);
        // Skip indexer Q/proj/score/select completely when context is guaranteed dense (<= top_k + kpool - 1).
        // head_key() splits DSA graphs at this exact boundary (0 = dense, 1 = sparse), so it is 100% graph-safe!
        const bool always_dense = (pos + n <= (int64_t) idx_top_k_ + kpool_ - 1);
        if (!always_dense) dsa_select_at(B, n);
        if (q8()) {
            dsa_attend_decode_at_q8(qabs_, B.lat_q8, B.lat_scale, sel_, sel_stride_, idx_top_k_, kpool_, at_, n,
                                    akeys_, akeys_n_, kqv_, kv_rank_, n_head_, 1.f / std::sqrt((float) mla_k_), st_);
        } else {
            dsa_attend_decode_at(qabs_, B.lat, sel_, sel_stride_, idx_top_k_, kpool_, at_, n, akeys_, akeys_n_, kqv_,
                                 kv_rank_, n_head_, 1.f / std::sqrt((float) mla_k_), st_);
        }
        lin(B.v_b, kqv_, vout_, n, nullptr, mla_v_);
        lin(B.wo, vout_, ao_, n);
        return;
    }
    if (pf_lp_.active) pf_lp_mark(pf_lp_.attn_proj_ms);
#endif
    dsa_store(B, pos, n);
#if defined(STRATA_POLY_H100)
    if (pf_lp_.active) pf_lp_mark(pf_lp_.attn_store_ms);
#endif

    // While a token's pools all fit in top_k, every one is selected and its attention is plain causal attention.
    // That holds up to a position, so the tokens of a call are dense first and sparse after.
    const int64_t last_dense = (int64_t) idx_top_k_ + kpool_ - 2;
    const int dense = (int) std::clamp<int64_t>(last_dense - pos + 1, 0, n);
    if (dense < n) dsa_select(B, pos, dense, n - dense);
#if defined(STRATA_POLY_H100)
    if (q8()) {
        dsa_attend_prefill_h100_q8(blas_, qabs_, B.lat_q8, B.lat_scale, sel_, sel_stride_, idx_top_k_, kpool_, pos, n,
                                   dense, akeys_, akeys_n_, ascore_, ascore_n_, kqv_, kv_rank_, n_head_,
                                   1.f / std::sqrt((float) mla_k_), st_);
    } else {
        dsa_attend_prefill_h100(blas_, qabs_, B.lat, sel_, sel_stride_, idx_top_k_, kpool_, pos, n, dense, akeys_,
                                akeys_n_, ascore_, ascore_n_, kqv_, kv_rank_, n_head_, 1.f / std::sqrt((float) mla_k_),
                                st_);
    }
    if (pf_lp_.active) pf_lp_mark(pf_lp_.attn_core_ms);
#else
    // A prompt batch's tokens share their products, padded to the token with the most keys.  A few tokens get a
    // product each: a token of a window must come out as it would alone, to the last bit, and cuBLAS rounds a
    // product of another size another way.
    const int together = n < kStageRows ? 1 : std::min(rows_, kAttnRows);
    dsa_attend(blas_, qabs_, B.lat, sel_, sel_stride_, idx_top_k_, kpool_, pos, n, dense, akeys_, ascore_,
               together, kqv_, kv_rank_, n_head_, 1.f / std::sqrt((float) mla_k_), st_);
#endif
    lin(B.v_b, kqv_, vout_, n, nullptr, mla_v_);
    lin(B.wo, vout_, ao_, n);
#if defined(STRATA_POLY_H100)
    if (pf_lp_.active) pf_lp_mark(pf_lp_.attn_out_ms);
#endif
}

void Glm5Next::dense_ffn(Block& B, int il, int n) {
    lin_pair(B.ffn_gate, B.ffn_up, xn_, g_, u_, n, xq_);
#if defined(STRATA_POLY_H100)
    if (n < kStageRows && kernels::native_mmvq_supported((int) B.ffn_down.type) && (n_ff_ % 32 == 0) && n <= 64) {
        const float lim = clamp_shexp_[(size_t) il];
        kernels::native_swiglu_clamp_quantize_q8_1(g_, u_, q8_, n_ff_, n, std::isfinite(lim) ? lim : 0.f, st_);
        lin(B.ffn_down, h_, fo_, n, q8_);
        return;
    }
#endif
    swiglu_clamp(g_, u_, h_, n * n_ff_, clamp_shexp_[(size_t) il], st_);
    lin(B.ffn_down, h_, fo_, n);
}

// What ggml's MoE graph does for this model: sigmoid gates, the n_used largest of gate + bias, and weights from
// the bare gates.
void Glm5Next::route(int il, const float* logits, int32_t, int* ids, float* w, float* probs) const {
    const std::vector<float>& bias = blocks_[(size_t) il].probs_b;
    float* pick = probs + n_expert_;
    for (int e = 0; e < n_expert_; ++e) {
        probs[e] = 1.f / (1.f + std::exp(-logits[e]));
        pick[e] = probs[e] + bias[(size_t) e];
    }
    float sum = 0.f;
    for (int k = 0; k < n_used_; ++k) {
        int best = 0;
        for (int e = 1; e < n_expert_; ++e)
            if (pick[e] > pick[best]) best = e;
        pick[best] = -INFINITY;
        ids[k] = best;
        w[k] = probs[best];
        sum += w[k];
    }
    const float denom = w_norm_ ? std::max(sum, kMinWeightSum) : 1.f;
    for (int k = 0; k < n_used_; ++k) {
        w[k] /= denom;
        if (w_scale_ != 0.f) w[k] *= w_scale_;
    }
}

bool Glm5Next::route_card(int il, int n, int32_t* ids, float* w) {
    const Block& B = blocks_[(size_t) il];
#if defined(STRATA_POLY_H100)
    static const int pf_top_env = [] {
        const char* v = std::getenv("STRATA_H100_PF_TOP");
        return (v && *v) ? std::max(0, std::atoi(v)) : 0;
    }();
    const int pf_top = pf_top_env > 0 ? pf_top_env : opt_.prefill_top;
    const bool want_pf_route = (pf_mask_active_ && d_pf_mask_) || (pf_top > 0 && pf_top < n_used_);
    if (want_pf_route && n >= kStageRows &&
        n_expert_ <= hibana::kMaxRouteExperts && n_used_ <= hibana::kMaxRouteUsed) {
        hibana::route_prefill_masked_h100(rl_, fp(B.probs_b_dev), pf_mask_active_ ? d_pf_mask_ : nullptr,
                                          n_expert_, n_used_, n, w_norm_, w_scale_, ids, w, st_, pf_top);
        return true;
    }
    if (n <= hibana::kMaxRouteRows && n_expert_ <= hibana::kMaxRouteExperts && n_used_ <= hibana::kMaxRouteUsed) {
        const void* const* slots = d_slots_ ? (d_slots_ + (size_t) il * n_expert_) : nullptr;
        const int cold_cap = (opt_.moe_cold_cap > 0 && (n > 1 || opt_.moe_guarantee == 0)) ? opt_.moe_cold_cap : 0;
        hibana::route_budget_h100(rl_, fp(B.probs_b_dev), slots, n_expert_, n_used_, n, w_norm_, w_scale_,
                                  cold_cap, opt_.moe_guarantee, ids, w, st_);
        return true;
    }
#endif
    route_rows(rl_, n_expert_, n_used_, n, 1, 1.f, fp(B.probs_b_dev), nullptr, w_norm_, w_scale_, ids, w, st_);
    return true;
}

// The shared expert.  It runs on the GPU while the host routes.
void Glm5Next::moe_shared(const Layer& L, int il, int n) {
    lin_pair(L.sh_gate, L.sh_up, xn_, g_, u_, n, xq_);
#if defined(STRATA_POLY_H100)
    const int n_sh = L.sh_down.n_in;
    if (n < kStageRows && kernels::native_mmvq_supported((int) L.sh_down.type) && (n_sh % 32 == 0) && n <= 64) {
        const float lim = clamp_shexp_[(size_t) il];
        kernels::native_swiglu_clamp_quantize_q8_1(g_, u_, q8_, n_sh, n, std::isfinite(lim) ? lim : 0.f, st_);
        lin(L.sh_down, h_, fo_, n, q8_);
        return;
    }
#endif
    swiglu_clamp(g_, u_, h_, n * n_ff_exp_, clamp_shexp_[(size_t) il], st_);
    lin(L.sh_down, h_, fo_, n);
}

// A layer from its input to its router's copy (a dense layer: to its end).  A prompt batch's MoE (moe_rows) does
// its own routing.
void Glm5Next::layer_head(Layer& L, int il, int n) {
    Block& B = blocks_[(size_t) il];
#if defined(STRATA_POLY_H100)
    static const bool prof = [] {
        const char* v = std::getenv("STRATA_H100_PROF");
        return v && v[0] == '1';
    }();
    auto t_mark = [&](const char* tag, cudaEvent_t& e0) {
        if (!prof || n < kStageRows) return;
        cudaEvent_t e1 = nullptr;
        cudaEventCreate(&e1);
        cudaEventRecord(e1, cs(st_));
        cudaEventSynchronize(e1);
        float ms = 0.f;
        cudaEventElapsedTime(&ms, e0, e1);
        std::fprintf(stderr, "PROF blk=%d %s n=%d %.3f ms\n", il, tag, n, ms);
        cudaEventDestroy(e0);
        e0 = e1;
    };
    cudaEvent_t pe = nullptr;
    if (prof && n >= kStageRows) {
        cudaEventCreate(&pe);
        cudaEventRecord(pe, cs(st_));
    }
    if (pf_lp_.active && n >= kStageRows) pf_lp_start();
    const bool pf_skip_xq = (n >= kStageRows && mmq_ != nullptr && !rows_of_);
    xq_stale_ = pf_skip_xq;
    hibana::hc_pre_norm_q8_h100(blas_, r_, fp(B.hc_attn_fn), fp(B.hc_attn_scale), fp(B.hc_attn_base), fp(L.attn_norm),
                                mix_, mix_part_, hcw_, pf_skip_xq ? nullptr : cur_, xn_, pf_skip_xq ? nullptr : xq_,
                                n_embd_, n, rms_eps_, hc_eps_, sinkhorn_, st_, n >= kStageRows);
    if (pf_lp_.active && n >= kStageRows) pf_lp_mark(pf_lp_.hc_attn_ms);
    t_mark("hc_attn", pe);
#else
    hc_pre(r_, fp(B.hc_attn_fn), fp(B.hc_attn_scale), fp(B.hc_attn_base), mix_, hcw_, cur_, n_embd_, n, rms_eps_,
           hc_eps_, sinkhorn_, st_);
    rms_norm(cur_, fp(L.attn_norm), xn_, n_embd_, n, rms_eps_, st_);
    kernels::native_quantize_q8_1(xn_, xq_, n_embd_ * n, 1, st_);
#endif
    dbg("attn_in", il, xn_, n_embd_);
    if (B.dsa) dsa(B, pos_, n);
    else kda(B, n);
#if defined(STRATA_POLY_H100)
    t_mark(B.dsa ? "dsa" : "kda", pe);
#endif
    dbg("attn", il, ao_, n_embd_);
    hc_post(ao_, hcw_, r_, n_embd_, n, st_);

#if defined(STRATA_POLY_H100)
    hibana::hc_pre_norm_q8_h100(blas_, r_, fp(B.hc_ffn_fn), fp(B.hc_ffn_scale), fp(B.hc_ffn_base), fp(L.ffn_norm),
                                mix_, mix_part_, hcw_, pf_skip_xq ? nullptr : cur_, xn_, pf_skip_xq ? nullptr : xq_,
                                n_embd_, n, rms_eps_, hc_eps_, sinkhorn_, st_, n >= kStageRows);
    if (pf_lp_.active && n >= kStageRows) pf_lp_mark(pf_lp_.hc_ffn_ms);
    t_mark("hc_ffn", pe);
#else
    hc_pre(r_, fp(B.hc_ffn_fn), fp(B.hc_ffn_scale), fp(B.hc_ffn_base), mix_, hcw_, cur_, n_embd_, n, rms_eps_,
           hc_eps_, sinkhorn_, st_);
    rms_norm(cur_, fp(L.ffn_norm), xn_, n_embd_, n, rms_eps_, st_);
    kernels::native_quantize_q8_1(xn_, xq_, n_embd_ * n, 1, st_);
#endif
    dbg("ffn_in", il, xn_, n_embd_);
    if (!L.moe) {
        dense_ffn(B, il, n);
        dbg("ffn", il, fo_, n_embd_);
        hc_post(fo_, hcw_, r_, n_embd_, n, st_);
    } else if (!batched(L, n)) {
        moe_router(L, n);
    }
#if defined(STRATA_POLY_H100)
    if (pe) {
        t_mark(L.moe ? "post_hc" : "dense_ffn", pe);
        cudaEventDestroy(pe);
    }
#endif
}

// The draft block is one more sparse-attention layer.
void Glm5Next::block_attend(int64_t pos, int n) { dsa(blocks_[(size_t) n_layer_], pos, n); }
void Glm5Next::block_rows(int64_t pos, int n) { dsa_store(blocks_[(size_t) n_layer_], pos, n); }

}  // namespace strata::poly
