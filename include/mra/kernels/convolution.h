#ifndef MRA_KERNELS_CONVOLUTION_H
#define MRA_KERNELS_CONVOLUTION_H

#include <algorithm>
#include <cmath>
#include <numbers>
#include <iostream>
#include <tuple>
#include <vector>
#include "mra/misc/device_batch_pool.h"
#include "mra/tensor/sparsitymanager.h"
#include "mra/ops/mxm.h"
#include "mra/kernels/gaxpy.h"
#include "mra/ops/functions.h"
#include "mra/kernels/transform.h"
#include "mra/kernels/impl/convolution_accel.h"
#include "mra/misc/conv_mad.h"
#include "mra/misc/batch_size.h"
#include "mra/misc/key.h"
#include "mra/misc/maxk.h"
#include "mra/misc/types.h"
#include "mra/misc/platform.h"
#include "mra/tensor/tensorview.h"
#include "mra/tensor/child_slice.h"

namespace mra{

  template <Dimension NDIM>
  SCOPE size_type convolution_tmp_size(size_type K) {
    size_type K2NDIM = std::pow(K, NDIM);
    size_type TWOK2NDIM = std::pow(2*K, NDIM);
    // f0, resultc: K-sized. work1, work2, staged_in: 2K-sized. staged_in
    // holds a copy of this function's "in" (the running sum so far), taken
    // before any write into `result` -- which, when accumulate_tt reuses its
    // input node's own storage as the output (see its comment), aliases the
    // very same memory `in` reads from. See convolution_process_one's
    // staged_in comment for why the copy has to happen there.
    return 4*TWOK2NDIM + 2*K2NDIM; // f0, resultc, work1, work2, staged_in
  }

  namespace detail {

    /**
     * Returns the number of bytes of shared memory required to launch convolution_kernel with the given K.
     * Currently, only uses shared memory if using tensor cores. WE may want to put some tensors into shared memory
     * for other runs.
     */
    template<typename T>
    SCOPE constexpr size_type apply_conv_shmem_size(auto K) {
      size_type accel_smem_size = mra::accel::apply_conv_shmem_size<T>(K);
      if (accel_smem_size > 0) {
        return accel_smem_size;
      } else {
        return mTxmq_shmem_size<T>(2*K);
      }
    }

    /**
     * Thread block for the convolution kernels: max_thread_dims(2*K), with
     * the y dimension raised if needed so that the block holds at least
     * mra::accel::apply_conv_min_threads(K) threads (the tensor-core path in
     * apply_conv relies on it).
     */
    constexpr Dim3 conv_block_dims(size_type K) {
      Dim3 dims = max_thread_dims(2*K);
      const unsigned min_threads = mra::accel::apply_conv_min_threads(K);
      const unsigned xz = dims.x * dims.z;
      if (dims.y * xz < min_threads) {
        dims.y = (min_threads + xz - 1) / xz;
      }
      return dims;
    }

    /**
     * conv_block_dims, checked against MAX_THREADS_PER_BLOCK, the most any
     * convolution kernel is compiled for (see conv_launch_threads).
     */
    inline Dim3 conv_thread_dims(size_type K) {
      const Dim3 dims = conv_block_dims(K);
      if (dims.x * dims.y * dims.z > MAX_THREADS_PER_BLOCK) {
        throw std::runtime_error("convolution: MAX_THREADS_PER_BLOCK is too small for the "
                                 "tensor-core convolution (needs " +
                                 std::to_string(mra::accel::apply_conv_min_threads(K)) + " threads)");
      }
      return dims;
    }

    /**
     * The block size the convolution kernels are compiled for (their
     * LAUNCH_BOUNDS): conv_block_dims(K) for a compile-time K, so a block
     * smaller than MAX_THREADS_PER_BLOCK gets more registers per thread at
     * the same 2 blocks per SM; MAX_THREADS_PER_BLOCK for a run-time K.
     */
    template<typename KT>
    constexpr int conv_launch_threads() {
      if constexpr (is_ct_integral_v<KT>) {
        constexpr Dim3 dims = conv_block_dims(KT::value);
        return dims.x * dims.y * dims.z;
      } else {
        return MAX_THREADS_PER_BLOCK;
      }
    }

    /**
     * Calls launch(K) with K as a compile-time constant (mra::Int) for the
     * Ks that have a tensor-core path in the mma implementation (see
     * mra::accel::mma::apply_term_needs), and with K as a run-time value
     * otherwise. The kernels are compiled for these Ks on every backend;
     * where the tensor-core path does not apply (WMMA: K=6; HIP and host:
     * both), apply_conv falls back to the generic implementation.
     */
    template<typename LaunchFn>
    void with_ct_K(size_type K, LaunchFn&& launch) {
      switch (K) {
        case 8:  launch(Int<8>{}); break;
        case 6:  launch(Int<6>{}); break;
        default: launch(K);        break;
      }
    }


    template <typename T, Dimension NDIM,
              concepts::TensorViewArray<3, (size_t)NDIM> ViewTrans,
              concepts::TensorView<NDIM> ViewF,
              concepts::TensorView<NDIM> ViewResult,
              concepts::TensorView<NDIM> ViewWork1,
              concepts::TensorView<NDIM> ViewWork2>
    DEVSCOPE void conv_transform(
      const std::array<size_type, NDIM>& terms, // index of the term's matrix in each trans[d]
      const size_type dimk,
      const T mufac,
      const ViewTrans& trans,
      const ViewF& f,
      ViewResult& result,
      ViewWork1& work1,
      ViewWork2& work2)
    {
      size_type rank = dimk; // doing computation assuming full rank
      size_type size = 1;
      for (size_type i = 0; i < NDIM; ++i) size *= dimk;
      size_type dimi = size/dimk;

      // assume the tensors to be uninitialized
      work1 = 0.0;
      work2 = 0.0;

      T* work1ptr = work1.data();
      T* work2ptr = work2.data();

      //std::cout << "CONV_TRANSFORM: dimk " << dimk << " rank " << rank << " size " << size
      //          << " norm f " << normf(f) << " trans " << 0 << normf(trans[0](terms[0])) << std::endl;
      mTxmq(dimi, rank, dimk, work1ptr, f.data(), trans[0](terms[0]).data());

      size = rank * size / dimk;
      dimi = size / dimk;

      for (size_type d = 1; d < NDIM; ++d) {
        //std::cout << "CONV_TRANSFORM: dimk " << dimk << " rank " << rank << " size " << size  << " trans " << d << " norm " << norm(trans[d]) << std::endl;
        mTxmq(dimi, rank, dimk, work2ptr, work1ptr, trans[d](terms[d]).data());
        size = rank * size / dimk;
        dimi = size / dimk;
        std::swap(work1ptr, work2ptr);
      }

      detail::axpy_kernel_impl<T, NDIM>(work1, result, mufac);
      //std::cout << "CONV_TRANSFORM: dimk " << dimk << " rank " << rank << " size " << size
      //          << " result " << normf(result) << std::endl;

    }

    /**
     * See the comment on multiply_kernel_impl in mra/kernels/multiply.h for
     * why this uses explicitly-named template parameters instead of the
     * abbreviated (concept-constrained `auto`) form used elsewhere: too many
     * compiler-synthesized template parameters in one function trips an nvcc
     * EDG front-end assertion ("check_name_hiding_by_template_parameters").
     */
    template<typename T, Dimension NDIM,
             concepts::TensorViewArray<3, (size_t)NDIM> ViewTransr,
             concepts::TensorViewArray<3, (size_t)NDIM> ViewTranss,
             concepts::TensorView<4> ViewOpnorms,
             concepts::TensorView<NDIM> ViewF,
             concepts::TensorView<NDIM> ViewF0,
             concepts::TensorView<NDIM> ViewResultc,
             concepts::TensorView<NDIM> ViewResult,
             concepts::TensorView<NDIM> ViewWork1,
             concepts::TensorView<NDIM> ViewWork2,
             concepts::TensorView<NDIM> ViewWork1k,
             concepts::TensorView<NDIM> ViewWork2k>
    DEVSCOPE void muopxv_fast(
      int opid,
      auto K,
      const size_type mu,
      const T mufac,
      const T tol,
      const std::array<bool, 2>& at,
      const ViewTransr& transr,
      const ViewTranss& transs,
      const ViewOpnorms& opnorms,
      ViewF& f,
      ViewF0& f0,
      ViewResultc& resultc,
      ViewResult& result,
      ViewWork1& work1,
      ViewWork2& work2,
      ViewWork1k& work1_k,
      ViewWork2k& work2_k)
    {
      // the matrices of this term in the R/S views of each dimension
      std::array<size_type, NDIM> terms;
      for (Dimension d=0; d<NDIM; ++d) terms[d] = (size_type)opnorms(opid, mu, d, (size_type)NormId::Term);

      // R term
      double Rnorm = 1.0;
      for (Dimension d=0; d<NDIM; ++d) Rnorm *= opnorms(opid, mu, d, (size_type)NormId::Rnorm);
      if (at[0] && Rnorm > 1.e-20) {
        conv_transform<T, NDIM>(terms, 2*K, mufac, transr, f, result, work1, work2);
      }

      // S term
      double Snorm = 1.0;
      for (Dimension d=0; d<NDIM; ++d) Snorm *= opnorms(opid, mu, d, (size_type)NormId::Snorm);
      if (at[1] && Snorm > 0.0) {
        conv_transform<T, NDIM>(terms, K, -mufac, transs, f0, resultc, work1_k, work2_k);
      }
    }


    /**
     * Rebinds work1_k/work2_k to K-sized views of work1/work2's storage, on
     * behalf of the team lead only. Factored into its own function
     * for the same reason as compress_process_one_leader (see
     * mra/kernels/compress.h) and convolution_process_one_leader below:
     * nvcc was observed to miscompile a SHARED-tensor rebind directly
     * inside if(is_team_lead()){...} before a SYNCTHREADS() barrier. Uses
     * detail::broadcast_dims directly (bypassing TensorView's make_dims()
     * single-value-broadcast dispatch, itself a separate confirmed nvcc
     * miscompile site -- see reconstruct_process_one_leader's comment)
     * rather than passing K straight to the variadic-Dims constructor.
     */
    template<typename T, Dimension NDIM, typename KT, typename Work1T, typename Work2T,
             typename Work1KT, typename Work2KT>
    DEVSCOPE void apply_conv_leader(
      Work1T& work1,
      Work2T& work2,
      KT K,
      Work1KT& work1_k,
      Work2KT& work2_k)
    {
      work1_k = Work1KT(work1.data(), detail::broadcast_dims<typename Work1KT::dims_type>(K, std::make_index_sequence<NDIM>{}));
      work2_k = Work2KT(work2.data(), detail::broadcast_dims<typename Work2KT::dims_type>(K, std::make_index_sequence<NDIM>{}));
    }

    template<typename T, Dimension NDIM, bool SDone = false,
             concepts::TensorViewArray<3, (size_t)NDIM> ViewTransr,
             concepts::TensorViewArray<3, (size_t)NDIM> ViewTranss,
             concepts::TensorView<4> ViewOpnorms,
             concepts::TensorView<NDIM> ViewF,
             concepts::TensorView<NDIM> ViewF0,
             concepts::TensorView<NDIM> ViewResultc,
             concepts::TensorView<NDIM> ViewResult,
             concepts::TensorView<NDIM> ViewWork1,
             concepts::TensorView<NDIM> ViewWork2>
    DEVSCOPE void apply_conv(
      int opid,
      auto K,
      const T tol,
      const ViewTransr& transr,
      const ViewTranss& transs,
      const ViewOpnorms& opnorms,
      const std::array<bool, 2>& at,
      ViewF& f,
      ViewF0& f0,
      ViewResultc& resultc,
      ViewResult& result,  // size K, stores the sum
      ViewWork1& work1,
      ViewWork2& work2)
    {
      using dims_k_type = decltype(make_dims<NDIM>(K));
      using tensor_view_k_type = DenseTensorView<T, NDIM, dims_k_type>;
      SHARED tensor_view_k_type work1_k, work2_k;
      // cannot be SHARED because ctors won't run
      std::array<Slice,NDIM> s0 = std::array<Slice,NDIM>{Slice(0, K), Slice(0, K), Slice(0, K)};
      if (is_team_lead()) {
        apply_conv_leader<T, NDIM>(work1, work2, K, work1_k, work2_k);
      }

      const size_type rank = opnorms(opid, 0, 0, (size_type)NormId::Rank); // doing computation assuming full rank

      T optol = 0.01*tol/rank; // can potentially be a parameter

      if constexpr (!SDone) {
        f0 = f(s0);
      }

      // TODO: do we care about modified() operators?
      // SDone: resultc already holds the S term; only mma::apply_conv takes SDone
      bool accel_done;
      if constexpr (SDone) {
        accel_done = mra::accel::apply_conv<T, NDIM, true>(opid, K, optol, transr, transs, opnorms, at, f, f0,
                                   resultc, result);
      } else {
        accel_done = mra::accel::apply_conv<T, NDIM>(opid, K, optol, transr, transs, opnorms, at, f, f0,
                                   resultc, result);
      }
      if (!accel_done) {

        result = 0.0;
        resultc = 0.0;

        for (size_type mu = 0; mu < rank; ++mu) {
          T munorm = opnorms(opid, mu, 0, (size_type)NormId::MUnorm);
          if (munorm > optol) {
            T mufac = opnorms(opid, mu, 0, (size_type)NormId::Fac);
            muopxv_fast<T, NDIM>(opid, K, mu, mufac, tol/std::abs(mufac), at,
                                 transr, transs, opnorms,
                                 f, f0,
                                 resultc, result,
                                 work1, work2,
                                 work1_k, work2_k);
          }
        }
      }

      result(s0) += resultc;
    }

    /**
     * Combines a (fully summed) convolution result with the pre-existing `in` node and
     * applies the aggressive-screening threshold, writing the final per-function norm to
     * `resnorm_out` (if non-null).
     */
    template <typename T, Dimension NDIM, concepts::TensorView<NDIM> ViewIn, concepts::TensorView<NDIM> ViewResult>
    DEVSCOPE void convolution_finalize(
      const T fac,
      const T tol,
      const ViewIn& in,
      ViewResult& result,
      T* resnorm_out)
    {
      T resnorm = normf(result);
      bool above_threshold = (resnorm > (0.3 * tol / fac));

      // Accumulate input if not empty
      if (!in.empty()) {
        if (above_threshold) {
          /* add input values */
          result += in;
        } else {
          /* if input is empty, we can just copy the result to it */
          result = in;
        }
        resnorm = normf(result);
      } else if (!above_threshold) {
        /* if input is empty and result is below threshold, we can just leave it zero */
        result = 0.0;
        resnorm = 0.0;
      }
      if (resnorm_out != nullptr) {
        if (is_team_lead()) {
          *resnorm_out = resnorm;
        }
      }
    }

    /** See the comment on muopxv_fast above. */
    template <typename T, Dimension NDIM, bool SDone = false,
              concepts::TensorViewArray<3, (size_t)NDIM> ViewTransr,
              concepts::TensorViewArray<3, (size_t)NDIM> ViewTranss,
              concepts::TensorView<4> ViewOpnorms,
              concepts::TensorView<NDIM> ViewIn,
              concepts::TensorView<NDIM> ViewF,
              concepts::TensorView<NDIM> ViewF0,
              concepts::TensorView<NDIM> ViewResultc,
              concepts::TensorView<NDIM> ViewResult,
              concepts::TensorView<NDIM> ViewWork1,
              concepts::TensorView<NDIM> ViewWork2>
    DEVSCOPE void convolution_kernel_impl(
      Key<NDIM> key,
      int opid,
      Key<NDIM> displacement,
      auto K,
      const T fac,
      const T tol,
      const ViewTransr& transr,
      const ViewTranss& transs,
      const ViewOpnorms& opnorms,
      const std::array<bool, 2>& at,
      ViewIn& in,
      ViewF& f,
      ViewF0& f0,
      ViewResultc& resultc,
      ViewResult& result,  // size K, stores the sum
      ViewWork1& work1,
      ViewWork2& work2,
      T* resnorm_out)
    {
      SYNCTHREADS();
      const T cnorm = mra::normf(f);
      T opnorm = opnorms(opid, 0, 0, (size_type)NormId::Opnorm);
      auto smem_size = detail::apply_conv_shmem_size<T>(2*K);

      //std::cout << "MRA-APPLY key " << key << " disp " << displacement << " cnorm " << cnorm
      //          << " opnorm " << opnorm << " tol " << tol << std::endl;
      if ((cnorm * opnorm) > (tol / fac)) {
        apply_conv<T, NDIM, SDone>(opid, K, (tol / fac / cnorm), transr, transs,
                   opnorms, at, f, f0, resultc,
                   result, work1, work2);
      } else {
        result = 0.0;
      }

      convolution_finalize<T, NDIM>(fac, tol, in, result, resnorm_out);

      //std::cout << "MRA_OP_APPLY " << key << " disp " << displacement << " result " << resnorm << std::endl;

    }

    /**
     * Does the actual per-fnid setup work (finding fnid, rebinding
     * f0/resultc/work1/work2/f/in/result to this function's slice of the
     * batch), on behalf of the team lead only. Deliberately factored into
     * its own function -- see compress_process_one_leader's
     * comment in mra/kernels/compress.h (and reconstruct_process_one_leader's
     * in mra/kernels/reconstruct.h) for the full story: nvcc was observed to
     * miscompile the surrounding if(is_team_lead()){...} SYNCTHREADS()
     * pattern when this body was inlined here, corrupting SHARED state
     * across the barrier. Uses detail::broadcast_dims directly (bypassing
     * TensorView's make_dims() single-value-broadcast dispatch, itself a
     * separate confirmed nvcc miscompile site) rather than passing K/TWOK
     * straight to the variadic-Dims constructor.
     */
    template<typename T, Dimension NDIM, typename KT, typename TwoKT,
             typename F0T, typename ResultcT, typename Work1T, typename Work2T, typename StagedInT, typename FT, typename InT, typename ResultT>
    DEVSCOPE void convolution_process_one_leader(
      const T* in_data,   // the position's entries of in, f and result
      const T* f_data,
      T* result_data,
      T* tmp,
      KT K,
      TwoKT TWOK,
      size_type N,
      size_type tmp_pos,
      size_type tmp_slot,
      F0T& f0,
      ResultcT& resultc,
      Work1T& work1,
      Work2T& work2,
      StagedInT& staged_in,
      FT& f,
      InT& in,
      ResultT& result,
      size_type fnid,
      size_type& i,
      bool atomic_out,
      T*& out_ptr,
      T* resultc_ptr)
    {
      // fnid: the function id of position tmp_pos, see convolution_process_one
      i = fnid;

      const size_type K2NDIM = mra::pow(K, Int<NDIM>{});
      const size_type TWOK2NDIM = mra::pow(TWOK, Int<NDIM>{});
      T* block_tmp_ptr = &tmp[tmp_slot*convolution_tmp_size<NDIM>(K)];
      // construct temporaries and pass them to conv_transform
      f0        = F0T(&block_tmp_ptr[                      0], detail::broadcast_dims<typename F0T::dims_type>(K, std::make_index_sequence<NDIM>{}));
      // resultc_ptr: the S term computed by another kernel (SDone), else in tmp
      resultc   = ResultcT(resultc_ptr ? resultc_ptr : &block_tmp_ptr[K2NDIM], detail::broadcast_dims<typename ResultcT::dims_type>(K, std::make_index_sequence<NDIM>{}));
      work1     = Work1T(&block_tmp_ptr[              2*K2NDIM], detail::broadcast_dims<typename Work1T::dims_type>(TWOK, std::make_index_sequence<NDIM>{}));
      work2     = Work2T(&block_tmp_ptr[  TWOK2NDIM + 2*K2NDIM], detail::broadcast_dims<typename Work2T::dims_type>(TWOK, std::make_index_sequence<NDIM>{}));
      staged_in = StagedInT(&block_tmp_ptr[2*TWOK2NDIM + 2*K2NDIM], detail::broadcast_dims<typename StagedInT::dims_type>(TWOK, std::make_index_sequence<NDIM>{}));
      in        = InT(in_data, detail::broadcast_dims<typename InT::dims_type>(TWOK, std::make_index_sequence<NDIM>{}));
      f         = FT(f_data, detail::broadcast_dims<typename FT::dims_type>(TWOK, std::make_index_sequence<NDIM>{}));
      result    = ResultT(result_data, detail::broadcast_dims<typename ResultT::dims_type>(TWOK, std::make_index_sequence<NDIM>{}));
      if (atomic_out) {
        /* the block computes into its scratch (in place of staged_in, as `in` is empty)
         * and adds that to the shared result */
        out_ptr = result.data();
        result  = ResultT(&block_tmp_ptr[2*TWOK2NDIM + 2*K2NDIM], detail::broadcast_dims<typename ResultT::dims_type>(TWOK, std::make_index_sequence<NDIM>{}));
      }
    }

    /**
     * Processes one (node, function-index) pair: the per-block body shared by
     * both the unbatched convolution_kernel below and the batched
     * convolution_kernel_batched further down -- there is exactly one copy of
     * this logic to maintain instead of two near-identical grid-stride loops.
     * Returns the function index `i` it just processed (found via
     * find_nth_allocated_warp and set by convolution_process_one_leader; same
     * value on every thread in the block, courtesy of the SHARED `i`), so both callers
     * can demote result_view's sparsity state for that position right after
     * the call, on the same team-lead thread that just wrote resnorms[i], if
     * the computed norm turned out to be exactly zero -- no extra
     * synchronization needed, and no separate kernel launch either.
     */
    template <typename T, Dimension NDIM, bool SDone = false, typename TransrT, typename TranssT, typename OpnormsViewT,
              typename InViewT, typename FViewT, typename ResultViewT, typename ResnormsT>
    DEVSCOPE size_type convolution_process_one(
      Key<NDIM> key,
      Key<NDIM> displacement,
      auto K,
      const T fac,
      const T tol,
      const TransrT& transr,
      const TranssT& transs,
      const OpnormsViewT& opnorms_view,
      const std::array<bool, 2>& at,
      const InViewT& in_view,
      const FViewT& f_view,
      ResultViewT& result_view,
      ResnormsT& resnorms,
      T* tmp,
      size_type N,
      size_type tmp_pos,
      size_type tmp_slot,
      bool atomic_out = false,
      T* resultc_ptr = nullptr)  // SDone: the S term, already computed
    {
      auto TWOK = Int<2>{}*K;
      using dims_k_type = decltype(make_dims<NDIM>(K));
      using dims_2k_type = decltype(make_dims<NDIM>(TWOK));
      using tensor_view_k_type = DenseTensorView<T, NDIM, dims_k_type>;
      using tensor_view_2k_type = DenseTensorView<T, NDIM, dims_2k_type>;
      using const_tensor_view_2k_type = DenseTensorView<const T, NDIM, dims_2k_type>;
      SHARED tensor_view_k_type f0, resultc;
      SHARED tensor_view_2k_type work1, work2, result, staged_in;
      SHARED const_tensor_view_2k_type f, in;
      SHARED size_type i;
      SHARED T* out_ptr;    // atomic_out: where the block adds its result
      SHARED T atomic_norm; // atomic_out: the norm of the block's result

      // The function id of this position, searched for by the first warp.
      // result_view has exactly n_nonzero non-zero entries, so this
      // always finds a valid function id -- see submit_convolution_kernel.
      // Excluded (zero) functions' resnorms entries are pre-filled with
      // 0.0 host-side (see mra/tasks/convolution.h) since no block visits
      // them here.
      // The first warp also looks up the function's entries in the three views.
      size_type fnid = N;
      const T* in_data = nullptr;
      const T* f_data = nullptr;
      T* result_data = nullptr;
#ifdef HAVE_DEVICE_ARCH
      if (thread_id() < MRA_WARP_SIZE)
#endif
      {
        /* atomic_out: the positions are the source's non-zero functions, as several sources
         * add into the same result */
        fnid = atomic_out ? find_nth_nonzero_warp(N, tmp_pos, f_view) : find_nth_allocated_warp(N, tmp_pos, result_view);
        in_data = view_at_warp(in_view, fnid).data();
        f_data = view_at_warp(f_view, fnid).data();
        result_data = view_at_warp(result_view, fnid).data();
      }
      if (is_team_lead()) {
        convolution_process_one_leader<T, NDIM>(in_data, f_data, result_data, tmp, K, TWOK, N, tmp_pos, tmp_slot,
                                                f0, resultc, work1, work2, staged_in, f, in, result, fnid, i,
                                                atomic_out, out_ptr, resultc_ptr);
      }
      SYNCTHREADS();
      if (f_view.is_zero(i)) {
        /* copy input to output */
        result = in;
        if (!resnorms.empty()) {
          auto resnorm = normf(result);
          if (is_team_lead()) {
            resnorms[i] = resnorm;
          }
        }
        return i;
      }

      // Snapshot `in` into tmp-backed storage before anything below writes to
      // `result` -- result_view/out may be the SAME underlying storage as
      // in_view when accumulate_tt reuses its input node in place as the
      // output (see its comment in mra/tasks/convolution.h), and apply_conv/
      // convolution_kernel_impl's cheap-skip path both zero `result`
      // unconditionally before the final combination with `in` -- which would
      // otherwise read back zeros (or worse, the half-written new value)
      // instead of the original running sum.
      int opid = opnorms_view.dim(0) > 1 ? static_cast<int>(i) : 0; // TODO: this is a bit hacky, can we do better?

      if (atomic_out) {
        /* `in` is empty (result occupies staged_in's scratch): add the screened result to
         * the shared one, which the caller zeroed */
        convolution_kernel_impl<T, NDIM, SDone>(key, opid, displacement, K, fac, tol,
                                         transr, transs, opnorms_view, at, in, f, f0,
                                         resultc, result, work1, work2, &atomic_norm);
        SYNCTHREADS();
        if (atomic_norm != T(0)) {
          const T* src = result.data();
          const size_type size = result.size();
          for (size_type e = thread_id(); e < size; e += block_size()) atomic_add(out_ptr + e, src[e]);
        }
        SYNCTHREADS(); // the next position reuses the scratch
        return i;
      }

      staged_in = in;

      convolution_kernel_impl<T, NDIM, SDone>(key, opid, displacement, K, fac, tol,
                                       transr, transs, opnorms_view, at, staged_in, f, f0,
                                       resultc, result, work1, work2,
                                       resnorms.empty() ? nullptr : &resnorms[i]);
      return i;
    }

#if defined(MRA_CHECK_NORMS)
    /**
     * Debug-only, launched as its OWN kernel (grid of 1 block) immediately
     * before convolution_kernel below, on the same stream -- see
     * compress_verify_sparsity_kernel's comment (mra/kernels/compress.h) for
     * why this must not be inlined into convolution_kernel itself (a
     * same-launch race against find_nth_allocated's assert in other blocks
     * would let this check's own diagnostic go unprinted).
     *
     * n_nonzero was computed host-side (mra/tasks/convolution.h's `sparsity`,
     * = nonzero_if_any(in_node, contribution) for accumulate_tt, or a
     * single-view scan of f/contribution for shell0_tt) and used to both
     * allocate result_view's (out's) own sparsity and size this launch's
     * grid/tmp buffer -- so a single-view scan of result_view's own device
     * bitfield (not a fresh union of in_view/f_view) is the right
     * cross-check here, mirroring compress's p_in pattern (a single view
     * that's already the union, rather than reconstruct's node/from_parent
     * pair). Also verifies f_view (the contribution being absorbed this
     * step) doesn't have non-zero positions outside result_view's coverage
     * -- those would never be visited by this launch.
     */
    template<typename T, Dimension NDIM, concepts::TensorView<NDIM+1> ViewF, concepts::TensorView<NDIM+1> ViewResult>
    GLOBALSCOPE void convolution_verify_sparsity_kernel_single(
      Key<NDIM> key,
      size_type N,
      size_type n_nonzero,
      const ViewF f_view,
      ViewResult result_view)
    {
      if (is_team_lead()) {
        const size_type actual = count_union_nonzero(N, result_view);
        if (actual != n_nonzero) {
          THROWF("convolution_kernel: n_nonzero mismatch at level %d: host=%llu device=%llu (N=%llu)\n",
                 (int)key.level(), (unsigned long long)n_nonzero, (unsigned long long)actual, (unsigned long long)N);
        }
        const size_type bad_f = find_nonzero_not_in_union(N, f_view, result_view);
        if (bad_f != N) {
          THROWF("convolution_kernel: f_view non-zero at fnid=%llu (level %d) outside "
                 "result_view's coverage -- that position is never visited by this launch\n",
                 (unsigned long long)bad_f, (int)key.level());
        }
      }
    }
#endif // MRA_CHECK_NORMS

    template <typename T, Dimension NDIM,
              concepts::TensorView<NDIM+1> ViewIn,
              concepts::TensorView<NDIM+1> ViewF,
              concepts::TensorView<NDIM+1> ViewResult,
              concepts::TensorView<1> ViewResnorms,
              concepts::TensorViewArray<3, (size_t)NDIM> ViewTransr,
              concepts::TensorViewArray<3, (size_t)NDIM> ViewTranss,
              concepts::TensorView<4> ViewOpnorms,
              typename KT>
    LAUNCH_BOUNDS(conv_launch_threads<KT>())
    GLOBALSCOPE void convolution_kernel(
      Key<NDIM> key,
      Key<NDIM> displacement,
      KT K,
      size_type N,
      size_type n_nonzero,
      const T fac,
      const T tol,
      const ViewIn in_view,
      const ViewF f_view,
      ViewResult result_view,
      ViewResnorms resnorms,
      const ViewTransr transr,
      const ViewTranss transs,
      const ViewOpnorms opnorms_view,
      const std::array<bool, 2> at,
      T* tmp)
    {
      for (size_type pos = blockIdx.x; pos < n_nonzero; pos += gridDim.x) {
        size_type i = convolution_process_one<T, NDIM>(key, displacement, K, fac, tol, transr, transs, opnorms_view, at,
                                                        in_view, f_view, result_view, resnorms, tmp, N, pos, pos);
        // result_view's bitfield was populated optimistically (from the
        // structural union of the inputs' sparsity, via SparsityManager)
        // before this position's real value was known -- demote it now that
        // resnorms[i] says otherwise. Safe with no extra synchronization:
        // only this position's own block/team-lead thread ever touches
        // resnorms[i]/result_view's state for this i.
        if (!resnorms.empty() && is_team_lead() && resnorms[i] == 0.0) {
          result_view.set_state(i, SparsityState::ALLOCATED);
        }
      }

      // Finalize resnorms for positions convolution_process_one never visits
      // above (result_view.is_zero(i) -- structurally excluded from the
      // n_nonzero union, not just computed to zero). resnorms is
      // Allocate-scoped (see mra/tasks/convolution.h) so these entries hold
      // garbage otherwise; this set is disjoint from anything any block
      // writes above, so block 0 alone doing this is safe regardless of the
      // other blocks' progress. submit_convolution_kernel forces at least one
      // block whenever resnorms is non-empty, so this still runs even when
      // n_nonzero == 0.
      if (!resnorms.empty() && blockIdx.x == 0) {
        for (size_type i = threadIdx.x; i < N; i += blockDim.x) {
          if (result_view.is_zero(i)) {
            resnorms[i] = T(0);
          }
        }
      }
    }

  } // namespace detail

  template <typename T, Dimension NDIM,
            concepts::TensorView<NDIM+1> ViewIn,
            concepts::TensorView<NDIM+1> ViewF,
            concepts::TensorView<NDIM+1> ViewResult,
            concepts::TensorView<1> ViewResnorms,
            concepts::TensorViewArray<3, (size_t)NDIM> ViewTransr,
            concepts::TensorViewArray<3, (size_t)NDIM> ViewTranss,
            concepts::TensorView<4> ViewOpnorms>
  void submit_convolution_kernel(
    Key<NDIM> key,
	  Key<NDIM> displacement,
    size_type K,
    size_type N,
    size_type n_nonzero,
    const T fac,
    const T tol,
    const ViewIn& in_view,
    const ViewF& f_view,
    ViewResult& result_view,
    ViewResnorms& resnorms,
    const ViewTransr& transr,
    const ViewTranss& transs,
    const ViewOpnorms& opnorms,
    const std::array<bool, 2>& at,
    T* tmp,
    ttg::device::Stream stream)
#if defined(MRA_HAVE_KERNEL_DEFINITIONS)
  {
#if defined(MRA_CHECK_NORMS)
    // Separate, prior kernel on the same stream -- see
    // convolution_verify_sparsity_kernel_single's comment for why this must
    // not be inlined into convolution_kernel itself.
    CALL_KERNEL((detail::convolution_verify_sparsity_kernel_single<T, NDIM>), 1, 32, 0, stream,
                (key, N, n_nonzero, f_view, result_view));
    checkSubmit();
#endif // MRA_CHECK_NORMS

    Dim3 thread_dims = detail::conv_thread_dims(K);
    auto smem_size = detail::apply_conv_shmem_size<T>(K);

    // At least one block even when n_nonzero == 0, but only when resnorms is
    // actually in use (accumulate_tt's non-last_key calls pass an empty one
    // every time, the common case -- forcing a block there would be a wasted
    // launch for nothing): convolution_kernel's block 0 also finalizes
    // resnorms for positions never visited by the position loop (see its
    // comment), which must still happen when there's no real work otherwise.
    const size_type grid = (n_nonzero > 0 || resnorms.empty()) ? n_nonzero : size_type(1);

    //CONFIGURE_KERNEL((detail::convolution_kernel<T, NDIM>), smem_size);
    //auto in_view_k = make_ct_tensorview_from(in_view, in_view.dim(0), Int<16>{});
    detail::with_ct_K(K, [&](auto ctK) {
      CALL_KERNEL((detail::convolution_kernel<T, NDIM>), grid, thread_dims, smem_size, stream,
                  (key, displacement, ctK, N, n_nonzero, fac, tol, in_view, f_view, result_view,
                  resnorms, transr, transs, opnorms, at, tmp));
    });
    checkSubmit();
  }
#else
  ;
#endif // MRA_HAVE_KERNEL_DEFINITIONS

#ifndef MRA_ENABLE_HOST
  /**
   * Batching support for the convolution kernel, used by ttg::device::coop()/
   * TT::set_batch_matcher() in mra/tasks/convolution.h. Batching is unrestricted:
   * set_batch_matcher's predicate always returns true, so any tasks of the
   * same TT can end up in the same batch (up to max_batch_size), regardless of
   * level or displacement. Only K and fac are truly global constants shared by
   * every possible member; everything else that could vary -- tol, at,
   * transr, transs, opnorms -- travels PER MEMBER in the tuple below.
   * Level-only matching (an earlier, narrower version of this) already made
   * accumulate_tt's batches mostly size 1 in practice (two tasks rarely reach
   * the same level, let alone the same displacement, at the same moment); the
   * unrestricted matcher maximizes batch sizes at the cost of a few hundred
   * extra bytes of view/scalar descriptors per member (not the underlying
   * filter-matrix data, which TensorView only points to) and a device kernel
   * that no longer gets to assume anything is uniform across a launch besides
   * K/fac.
   */
  namespace detail {

    /**
     * Per-member argument bundle for convolution_kernel_batched. in_view/f_view
     * are only ever read inside the kernel; result_view/resnorms_view are
     * written. Constness is enforced at the point of use (via a `const auto&`
     * local binding before calling operator()) rather than in the tuple's
     * element types, since there is no converting constructor from
     * SparseTensorView<T,...> to SparseTensorView<const T,...> to build the
     * latter from the views the surrounding task already holds. tol/at/transr/
     * transs/opnorms are all per-member (see the batching-support comment
     * above for why) -- only K/fac stay batch-wide kernel parameters.
     */
    template <typename T, Dimension NDIM>
    using ConvolutionBatchArg = std::tuple<
      SparseTensorView<T, NDIM+1>,             // in_view
      SparseTensorView<T, NDIM+1>,             // f_view
      SparseTensorView<T, NDIM+1>,             // result_view
      DenseTensorView<T, 1>,                   // resnorms_view
      // No per-member tmp field anymore: every member's scratch comes out of
      // one shared, occupancy-sized pool instead (see GroupedBatchPool::
      // ensure_scratch / submit_convolution_kernel_batched), indexed by
      // blockIdx.x rather than this member's own local position.
      size_type,                               // n: number of blocks (functions) this member contributes
      std::array<DenseTensorView<const T, 3>, NDIM>, // transr (this member's own operator data)
      std::array<DenseTensorView<const T, 3>, NDIM>, // transs
      DenseTensorView<T, 4>,                   // opnorms
      T,                                       // tol: this member's own truncate_tol(...)
      std::array<bool, 2>                      // at: this member's own apply-terms flags
      // No sparsity_offset field anymore: sparsity scatter and resnorms
      // zero-init are both done as part of the H2D transfer itself now (see
      // submit_convolution_batch_leader/submit_grouped_copy's comments), not
      // by a device kernel reading an offset out of this struct.
    >;

    /* Named indices into ConvolutionBatchArg, so callers don't sprinkle magic
     * std::get<N> numbers across the kernel, submit function, and marshaling loop. */
    struct ConvolutionBatchArgIdx {
      static constexpr std::size_t in_view         = 0;
      static constexpr std::size_t f_view          = 1;
      static constexpr std::size_t result_view     = 2;
      static constexpr std::size_t resnorms_view   = 3;
      static constexpr std::size_t n               = 4;
      static constexpr std::size_t transr          = 5;
      static constexpr std::size_t transs          = 6;
      static constexpr std::size_t opnorms         = 7;
      static constexpr std::size_t tol             = 8;
      static constexpr std::size_t at              = 9;
    };

    /**
     * The S term of each position of convolution_kernel_batched, one warp per
     * position, into s_result[pos * K^3], which that kernel then adds (SDone).
     * Skips f zero, gated out and !at[1] (s_result unread or zeroed there).
     */
    template <typename T, Dimension NDIM, typename KT>
    LAUNCH_BOUNDS(mra::accel::apply_conv_s_warps * 32)
    GLOBALSCOPE void convolution_s_kernel_batched(
      ConvolutionBatchArg<T, NDIM>* args,     // device ptr, size == num_members
      const size_type* member_offsets,        // device ptr, size == num_members+1
      size_type num_members,
      size_type total_nonzero,
      T* s_result,                            // total_nonzero x K^3
      KT K,
      const T fac,
      bool atomic_out)                        // positions as in convolution_kernel_batched
    {
      using idx = ConvolutionBatchArgIdx;
      constexpr int NW = mra::accel::apply_conv_s_warps;
      const int warp = thread_id() / 32;
      const size_type nwarps = size_type(gridDim.x) * NW;
      const size_type K2NDIM = mra::pow(K, Int<NDIM>{});
      for (size_type pos = size_type(blockIdx.x) * NW + warp; pos < total_nonzero; pos += nwarps) {
        size_type local_pos;
        const size_type member = find_member_for_pos_warp(member_offsets, num_members, pos, &local_pos);
        auto& arg = args[member];
        if (!std::get<idx::at>(arg)[1]) continue;
        const auto& f_view = std::get<idx::f_view>(arg);
        const size_type n = std::get<idx::n>(arg);
        const size_type i = atomic_out ? find_nth_nonzero_warp(n, local_pos, f_view)
                                       : find_nth_allocated_warp(n, local_pos, std::get<idx::result_view>(arg));
        if (f_view.is_zero(i)) continue;
        const auto& opnorms = std::get<idx::opnorms>(arg);
        const int opid = opnorms.dim(0) > 1 ? static_cast<int>(i) : 0;
        T* resultc = &s_result[pos * K2NDIM];
        mra::accel::apply_conv_s_warp<T, NDIM, conv_launch_threads<KT>()>(opid, K, fac, std::get<idx::tol>(arg),
                                                                          std::get<idx::transs>(arg), opnorms,
                                                                          view_at_warp(f_view, i).data(), resultc);
      }
    }

    /**
     * One combined launch covering every non-zero function position across
     * all members of the batch, flattened into a single 1D grid of size
     * total_nonzero -- no padding blocks for members with fewer functions
     * than others, no blocks wasted on positions already known to be zero.
     * member_offsets (size num_members+1) names, for a given global grid
     * position, which member a block belongs to and that member's own
     * compact local position (find_member_for_pos, an O(num_members) scan
     * -- cheap since num_members is small); convolution_process_one's team
     * lead then turns that local position into a real function id via an
     * on-device scan of that member's own result_view sparsity
     * (find_nth_allocated). This makes convolution_kernel_batched a thin
     * wrapper: look up one work item and hand off to the exact same
     * per-(node, function) body convolution_kernel itself uses
     * (convolution_process_one, defined above with convolution_kernel_impl).
     */
    template <typename T, Dimension NDIM, typename KT>
    LAUNCH_BOUNDS(conv_launch_threads<KT>())
    GLOBALSCOPE void convolution_kernel_batched(
      ConvolutionBatchArg<T, NDIM>* args,     // device ptr, size == num_members
      const size_type* member_offsets,        // device ptr, size == num_members+1
      size_type num_members,
      size_type total_nonzero,
      T* shared_tmp,                          // one shared, occupancy-sized scratch pool for
                                               // the whole launch -- indexed by blockIdx.x, not
                                               // per-member (see GroupedBatchPool::ensure_scratch)
      T* s_result,                            // with SDone: the S terms (convolution_s_kernel_batched)
      KT K,
      const T fac,
      bool atomic_out)                        // add each member's result to its result_view, see
                                               // convolution_process_one; positions are f's non-zeros
    {
      using idx = ConvolutionBatchArgIdx;
      SHARED size_type member;
      SHARED size_type local_pos;

      for (size_type pos = blockIdx.x; pos < total_nonzero; pos += gridDim.x) {
        // looked up by the whole first warp (see find_member_for_pos_warp)
        if (thread_id() < 32) {
          size_type lp;
          const size_type m = find_member_for_pos_warp(member_offsets, num_members, pos, &lp);
          if (is_team_lead()) {
            member = m;
            local_pos = lp;
          }
        }
        SYNCTHREADS();
        auto& arg = args[member];
        const size_type member_N = std::get<idx::n>(arg);
        auto& result_view = std::get<idx::result_view>(arg);
        auto& resnorms_view = std::get<idx::resnorms_view>(arg);

        constexpr bool SDone = mra::accel::apply_conv_splits_s<KT>();
        size_type i = convolution_process_one<T, NDIM, SDone>(Key<NDIM>{}, Key<NDIM>{}, K, fac, std::get<idx::tol>(arg),
                                         std::get<idx::transr>(arg), std::get<idx::transs>(arg),
                                         std::get<idx::opnorms>(arg), std::get<idx::at>(arg),
                                         std::get<idx::in_view>(arg), std::get<idx::f_view>(arg),
                                         result_view, resnorms_view,
                                         shared_tmp, member_N, local_pos, blockIdx.x, atomic_out,
                                         SDone ? &s_result[pos * mra::pow(K, Int<NDIM>{})] : nullptr);
        // See convolution_kernel's comment: demote this member's result_view
        // state for i now that resnorms_view[i] is known -- same inline
        // check as the unbatched path, replacing the old, separately
        // launched convolution_prune_zero_norm_kernel_batched.
        if (!resnorms_view.empty() && is_team_lead() && resnorms_view[i] == 0.0) {
          result_view.set_state(i, SparsityState::ALLOCATED);
        }
      }
    }

#if defined(MRA_CHECK_NORMS)
    /**
     * Debug-only: cross-checks, for every member, that the flattened launch
     * grid's slice for that member (member_offsets[m+1] - member_offsets[m],
     * a running sum of each member's own host-computed n_nonzero -- see
     * submit_convolution_batch_leader) agrees with a fresh on-device scan of
     * that same member's result_view (a single-view scan suffices -- see
     * convolution_verify_sparsity_kernel_single's comment). One block per
     * member. Launched (gated by MRA_CHECK_NORMS) immediately AFTER
     * submit_grouped_copy and before convolution_kernel_batched in
     * submit_convolution_kernel_batched -- unlike reconstruct's batched
     * check, this one must run after that transfer, since result_view's own
     * device bitfield (what's being checked here) is exactly what it just
     * scattered (see submit_grouped_copy).
     */
    template <typename T, Dimension NDIM>
    GLOBALSCOPE void convolution_verify_sparsity_kernel(
      ConvolutionBatchArg<T, NDIM>* args,     // device ptr, size == num_members
      const size_type* member_offsets)        // device ptr, size == num_members+1
    {
      using idx = ConvolutionBatchArgIdx;

      const size_type member = blockIdx.x;
      if (is_team_lead()) {
        auto& arg = args[member];
        const size_type member_N = std::get<idx::n>(arg);
        const size_type expected = member_offsets[member + 1] - member_offsets[member];
        auto& result_view = std::get<idx::result_view>(arg);
        const size_type actual = count_union_nonzero(member_N, result_view);
        if (actual != expected) {
          THROWF("convolution_kernel_batched: n_nonzero mismatch for batch member %llu: "
                 "host=%llu device=%llu (N=%llu)\n",
                 (unsigned long long)member, (unsigned long long)expected,
                 (unsigned long long)actual, (unsigned long long)member_N);
        }
        auto& f_view = std::get<idx::f_view>(arg);
        const size_type bad_f = find_nonzero_not_in_union(member_N, f_view, result_view);
        if (bad_f != member_N) {
          THROWF("convolution_kernel_batched: f_view non-zero at fnid=%llu for batch member %llu "
                 "outside result_view's coverage -- that position is never visited by this launch\n",
                 (unsigned long long)bad_f, (unsigned long long)member);
        }
      }
    }
#endif // MRA_CHECK_NORMS

  } // namespace detail

  /**
   * Batched counterpart of submit_convolution_kernel: launches one kernel on
   * behalf of every member already marshaled into slot.args (by the caller,
   * via detail::submit_convolution_batch_leader below), sharing only (K, fac)
   * across the whole batch -- tol/at/transr/transs/opnorms are per-member,
   * already inside slot.args. Grid is 1D over total_nonzero -- see
   * convolution_kernel_batched's comment for why. slot.offsets carries the
   * small per-member offsets array (size num_members+1), assembled by
   * submit_convolution_batch_leader alongside slot.args and slot.extra_dsts/
   * extra_srcs/extra_sizes (the per-member sparsity-scatter and
   * resnorms-zero destinations -- see submit_grouped_copy's comment) in the
   * same GroupedBatchPool slot -- one event for the whole launch instead of
   * separate ones per region.
   */
  template <typename T, Dimension NDIM>
  void submit_convolution_kernel_batched(
    detail::GroupedBatchPool<detail::ConvolutionBatchArg<T, NDIM>>& pool,
    typename detail::GroupedBatchPool<detail::ConvolutionBatchArg<T, NDIM>>::slot_t& slot,
    size_type total_nonzero,
    size_type K,
    const T fac,
    ttg::device::Stream stream,
    bool atomic_out = false)
#if defined(MRA_HAVE_KERNEL_DEFINITIONS)
  {
    using idx = detail::ConvolutionBatchArgIdx;
    using arg_t = detail::ConvolutionBatchArg<T, NDIM>;
    const size_type num_members = static_cast<size_type>(slot.args.size());

    // Single combined H2D transfer for args/offsets, plus every member's
    // sparsity-scatter and resnorms-zero destination copy -- see
    // submit_grouped_copy.
    detail::submit_grouped_copy<arg_t>(slot, num_members, slot.offsets.size(), pool.device_id, stream);

#if defined(MRA_CHECK_NORMS)
    if (!atomic_out) { // with atomic_out, the slices are f's non-zeros, not result_view's
    // Debug-only: verify the flattened grid's per-member slice (derived from
    // each member's host-computed n_nonzero) still matches a fresh on-device
    // scan of that member's result_view -- must run AFTER the scatter above,
    // since result_view's own device bitfield is exactly what that scatter
    // just wrote. See convolution_verify_sparsity_kernel's comment.
    CALL_KERNEL((detail::convolution_verify_sparsity_kernel<T, NDIM>), num_members, 32, 0, stream,
                (slot.dev_args, slot.dev_offsets));
    checkSubmit();
    }
#endif // MRA_CHECK_NORMS

    Dim3 thread_dims = detail::conv_thread_dims(K);
    auto smem_size = detail::apply_conv_shmem_size<T>(K);
    const int threads = static_cast<int>(thread_dims.x) * static_cast<int>(thread_dims.y) * static_cast<int>(thread_dims.z);

    // total_nonzero can run into the thousands for a large batch, far beyond
    // what the device can run concurrently -- cap the grid at actual
    // occupancy and let convolution_kernel_batched's own grid-stride loop
    // (see its comment) pick up the rest, rather than submitting one
    // immediately-resident block per position.
    //
    // Sparsity demotion for a member position whose computed norm turns out
    // to be exactly zero happens inline inside convolution_kernel_batched
    // itself (see convolution_process_one's comment) -- no separate
    // post-launch prune kernel needed.
    // Scratch is sized from grid_cap -- a fixed bound for this kernel/device,
    // independent of total_nonzero -- not from grid_x, so ensure_scratch's
    // first allocation already covers every later launch and never needs to
    // grow (see its comment for why growing it would be unsafe).
    detail::with_ct_K(K, [&](auto ctK) {
      size_type grid_cap = detail::kernel_grid_cap(detail::convolution_kernel_batched<T, NDIM, decltype(ctK)>, threads, smem_size);
      size_type grid_x = std::min<size_type>(total_nonzero, grid_cap);
      constexpr bool SDone = mra::accel::apply_conv_splits_s<decltype(ctK)>();
      // with SDone, the positions' S terms follow the blocks' scratch
      const std::size_t tmp_elems = static_cast<std::size_t>(grid_cap) * convolution_tmp_size<NDIM>(K);
      const std::size_t s_elems = SDone ? static_cast<std::size_t>(total_nonzero) * mra::pow(K, Int<NDIM>{}) : 0;
      T* shared_tmp = pool.template ensure_scratch<T>(slot, tmp_elems + s_elems);
      T* s_result = SDone ? shared_tmp + tmp_elems : nullptr;
      // an empty grid (no nonzero function in the batch) is an invalid launch
      if (grid_x > 0) {
        if constexpr (SDone) {  // the S term first, one warp per position
          constexpr int s_warps = mra::accel::apply_conv_s_warps;
          size_type grid_s = std::min<size_type>((total_nonzero + s_warps - 1) / s_warps,
              detail::kernel_grid_cap(detail::convolution_s_kernel_batched<T, NDIM, decltype(ctK)>, s_warps * 32, 0, 1));
          CALL_KERNEL((detail::convolution_s_kernel_batched<T, NDIM>), grid_s, s_warps * 32, 0, stream,
                      (slot.dev_args, slot.dev_offsets, num_members, total_nonzero, s_result, ctK, fac, atomic_out));
        }
        CALL_KERNEL((detail::convolution_kernel_batched<T, NDIM>), grid_x, thread_dims, smem_size, stream,
                    (slot.dev_args, slot.dev_offsets, num_members, total_nonzero, shared_tmp, s_result, ctK, fac, atomic_out));
      }
    });
    checkSubmit();

    pool.mark_submitted(slot, stream);
  }
#else
  ;
#endif // MRA_HAVE_KERNEL_DEFINITIONS

  namespace detail {

    /**
     * Shared by shell0_tt and accumulate_tt in mra/tasks/convolution.h: given
     * the batch_view returned by their own `co_await ttg::device::coop<KeyT>(...)`
     * (which must stay inline in each coroutine -- only the ordinary,
     * non-suspending code below is worth sharing), marshal every member into
     * the current device's pool and submit one combined kernel launch if this
     * task is the batch's leader. Each member's OWN tol/transr/transs/opnorms/at
     * are read from its own coop() args (get<5..9>), not shared across the
     * batch -- see the batching-support comment on ConvolutionBatchArg for why.
     *
     * Sparsity: each member also passes its own `out` tensor (get<10>(), the
     * real Tensor -- not just its view) through coop(), so this leader can
     * read its RangeSparsityBase-backed sparsity directly (no per-member
     * SparsityManager/MockTensor allocation), stage every member's bytes
     * into the slot's own pinned sparsity region (part of the same
     * GroupedBatchPool slot as slot.args/slot.offsets, not the separate
     * process-wide pool SparsityManager uses for non-batched pushes -- see
     * sparsitymanager.h), and queue a direct copy from that staged slice
     * straight to `m_out`'s own device buffer -- which is exactly where its
     * inline sparsity bitfield starts (see submit_grouped_copy's comment) --
     * as one of slot.extra_dsts/extra_srcs/extra_sizes' entries, which
     * submit_convolution_kernel_batched's single submit_grouped_copy call
     * scatters to its final destination before the compute kernel runs.
     *
     * resnorms: each member also now passes its own `resnorms` Tensor
     * (get<12>(), the real Tensor -- separate from resnorms_view, get<3>(),
     * which is what the compute kernel itself uses) through coop(), purely
     * so this leader can queue a second extra-copy entry per member: a
     * zero-fill (nullptr source) of `m_resnorms`'s own device buffer,
     * covering positions
     * convolution_process_one won't visit for this member (mirroring
     * convolution_kernel's unbatched tail pass -- see its comment). Skipped
     * for a non-last-key accumulate_tt member, which passes an empty
     * resnorms_view/tensor through coop() (get<3>().empty()).
     *
     * Flattening: each member also passes its own n_nonzero (get<11>())
     * through coop() -- already computed independently of batching,
     * per-member, in mra/tasks/convolution.h. The leader turns those into a
     * tiny (num_members+1)-entry offsets array (a running sum of
     * n_nonzero), so the combined kernel can launch exactly total_nonzero
     * blocks and each one can find its member with an O(num_members) scan
     * (find_member_for_pos) instead of indexing a per-function list -- see
     * convolution_kernel_batched.
     *
     * `total_functions` is the whole FunctionSet's total function count
     * (fixed for this operation's entire run, unlike any single member's
     * own structural N) -- used only to size the sparsity-byte staging
     * region's first allocation to a fixed upper bound
     * (max_batch_size * total_functions), so it never needs to grow after
     * that, and to size the shared zero-source buffer's eventual max extent
     * (every member's resnorms is at most total_functions elements).
     */
    template <typename T, Dimension NDIM, typename BatchView>
    void submit_convolution_batch_leader(
      BatchView& batch,
      GroupedBatchPoolRegistry<ConvolutionBatchArg<T, NDIM>>& registry,
      size_type K,
      const T fac,
      size_type total_functions)
    {
      if (!batch.is_leader()) return;
      BatchRange batch_range("convolution", batch.size());

      const std::size_t nb = batch.size();
      const auto device = ttg::device::current_device();
      auto& pool = registry.get(device);

      // Args/offsets regions sized to a fixed upper bound (max_batch_size,
      // +1 for offsets), and the sparsity staging region to max_batch_size *
      // total_functions bytes (every member contributes at most
      // total_functions bytes) -- not the exact sizes needed this launch --
      // so the slot's device buffers are each allocated once, on first use,
      // and never resized after that.
      const size_type max_sparsity_bytes =
          static_cast<size_type>(registry.get_max_batch_size()) * total_functions;
      auto& slot = pool.acquire(registry.get_max_batch_size(), registry.get_max_batch_size() + 1, max_sparsity_bytes);
      slot.args.clear();
      slot.offsets.resize(nb + 1);
      slot.offsets[0] = 0;
      slot.extra_dsts.clear();
      slot.extra_srcs.clear();
      slot.extra_sizes.clear();
      slot.extra_dsts.reserve(2 * nb);  // sparsity + resnorms destination per member, upper bound
      slot.extra_srcs.reserve(2 * nb);
      slot.extra_sizes.reserve(2 * nb);

      // Logical (used) sparsity-byte size for this launch varies (different
      // nodes can have different structural N), unlike the slot's capacity
      // above.
      size_type total_sparsity_bytes = 0;
      for (std::size_t m = 0; m < nb; ++m) {
        total_sparsity_bytes += static_cast<size_type>(batch[m].template get<2>().dim(0));
      }
      slot.sparsity.resize(total_sparsity_bytes);

      /* With results_via_slot(), a member may pass its resnorms tensor's host memory as its
       * resnorms view (see make_convolution): the kernel then writes the norms into the slot
       * instead (see GroupedBatchPool::add_result). Other members pass the device view. */
      auto resnorms_to_host = [&](auto& b) {
        const auto& view = b.template get<3>();
        return !view.empty() && view.data() == b.template get<11>().buffer().host_ptr();
      };
      bool slot_results = false;
      if (results_via_slot()) {
        std::size_t result_bytes = 0;
        for (std::size_t m = 0; m < nb; ++m) {
          if (resnorms_to_host(batch[m])) {
            result_bytes += (batch[m].template get<2>().dim(0) * sizeof(T) + 15) / 16 * 16;
          }
        }
        slot_results = result_bytes > 0;
        if (slot_results) pool.begin_results(slot, result_bytes);
      }

      size_type sparsity_offset = 0;
      for (std::size_t m = 0; m < nb; ++m) {
        auto& m_in            = batch[m].template get<0>();
        auto& m_f             = batch[m].template get<1>();
        auto& m_result        = batch[m].template get<2>();
        auto& m_resnorms      = batch[m].template get<3>();
        // No per-member tmp extraction anymore -- see ConvolutionBatchArg's
        // comment: every member's scratch now comes from one shared,
        // occupancy-sized pool instead (ensure_scratch in
        // submit_convolution_kernel_batched).
        auto& m_transr        = batch[m].template get<4>();
        auto& m_transs        = batch[m].template get<5>();
        auto& m_opnorms       = batch[m].template get<6>();
        auto& m_tol           = batch[m].template get<7>();
        auto& m_at            = batch[m].template get<8>();
        auto& m_out           = batch[m].template get<9>(); // real out tensor: sparsity source AND this member's scatter destination
        const size_type m_n_nonzero = batch[m].template get<10>();
        auto& m_resnorms_tensor = batch[m].template get<11>(); // real resnorms tensor: this member's zero-fill destination
        const size_type n = static_cast<size_type>(m_result.dim(0)); // structural N

        sparsity_to_bytes(m_out.sparsity(), reinterpret_cast<SparsityState*>(&slot.sparsity[sparsity_offset]), n);
        slot.extra_dsts.push_back(const_cast<T*>(m_out.buffer().device_ptr_on(device)));
        slot.extra_srcs.push_back(&slot.sparsity[sparsity_offset]);
        slot.extra_sizes.push_back(n);
        sparsity_offset += n;

        if (slot_results && resnorms_to_host(batch[m])) {
          /* zero-filled: the kernel only visits out's non-zero functions */
          DenseTensorView<T, 1> resnorms_slot(pool.template add_result<T>(slot, m_resnorms.data(), n, true), n);
          slot.args.emplace_back(m_in, m_f, m_result, resnorms_slot, n,
                                 m_transr, m_transs, m_opnorms, m_tol, m_at);
        } else {
          if (!m_resnorms.empty()) {
            slot.extra_dsts.push_back(const_cast<T*>(m_resnorms_tensor.buffer().device_ptr_on(device)));
            slot.extra_srcs.push_back(nullptr); // zero-fill, see GroupedBatchPool::slot_t::extra_srcs
            slot.extra_sizes.push_back(n * sizeof(T));
          }
          slot.args.emplace_back(m_in, m_f, m_result, m_resnorms, n,
                                 m_transr, m_transs, m_opnorms, m_tol, m_at);
        }

        slot.offsets[m + 1] = slot.offsets[m] + m_n_nonzero;
      }
      const size_type total_nonzero = slot.offsets[nb];
      submit_convolution_kernel_batched<T, NDIM>(pool, slot, total_nonzero, K, fac, ttg::device::current_stream());
    }

    /**
     * The batched sum behind the chunked contributions of make_convolution: one member adds up
     * to conv_sum_max_srcs nodes (srcs) into out, for every function out has allocated. A
     * source that is zero at a function adds nothing there. With resnorms non-empty the member
     * also writes the norm of each function of out, and demotes a function whose norm is
     * exactly zero to allocated-but-zero, as the convolution kernel does; resnorms of the
     * functions out does not allocate are zero-filled by the caller's grouped copy.
     */
    /**
     * Points dst at src's data: a TensorView's copy assignment copies the elements (see its
     * operator=), the move assignment rebinds.
     */
    template <typename ViewT, typename SrcT>
    inline void rebind_view(ViewT& dst, SrcT&& src) {
      dst = ViewT(std::forward<SrcT>(src));
    }

    inline constexpr size_type conv_sum_max_srcs = 32;

    template <typename T, Dimension NDIM>
    struct ConvSumBatchArg {
      SparseTensorView<T, NDIM+1> out;
      DenseTensorView<T, 1> resnorms;
      size_type n = 0;      // functions of out
      size_type nsrcs = 0;
      bool accumulate = false; // add the sources to out instead of overwriting it
      std::array<SparseTensorView<T, NDIM+1>, conv_sum_max_srcs> srcs;
    };

    template <typename T, Dimension NDIM>
    LAUNCH_BOUNDS(MAX_THREADS_PER_BLOCK)
    GLOBALSCOPE void conv_sum_kernel_batched(
      ConvSumBatchArg<T, NDIM>* args,     // device ptr, size == num_members
      const size_type* member_offsets,    // device ptr, size == num_members+1
      size_type num_members,
      size_type total)
    {
      using out_view_t = std::remove_cvref_t<decltype(args[0].out(size_type(0)))>;
      SHARED size_type member;
      SHARED size_type fnid;
      /* the views of the item's function, found once per item by the first warp: indexing
       * a sparse view counts the allocated entries before the function (see offset_of) */
      SHARED out_view_t out_s;
      SHARED const T* src_ptrs[conv_sum_max_srcs];
      for (size_type pos = blockIdx.x; pos < total; pos += gridDim.x) {
#ifdef HAVE_DEVICE_ARCH
        if (thread_id() < MRA_WARP_SIZE)
#endif
        {
          size_type lp;
          const size_type m = find_member_for_pos_warp(member_offsets, num_members, pos, &lp);
          const auto& marg = args[m];
          const size_type f = find_nth_allocated_warp(marg.n, lp, marg.out);
          auto o = view_at_warp(args[m].out, f);
          for (size_type j = 0; j < marg.nsrcs; ++j) {
            const T* p = view_at_warp(marg.srcs[j], f).data(); // marg is const: nullptr if zero
            if (is_team_lead()) src_ptrs[j] = p;
          }
          if (is_team_lead()) {
            member = m;
            fnid = f;
            out_s = std::move(o);
          }
        }
        SYNCTHREADS();
        auto& arg = args[member];
        const size_type i = fnid;
        auto out = out_s;
        T* out_ptr = out.data();
        const size_type size = out.size();
        for (size_type e = thread_id(); e < size; e += block_size()) {
          T sum = T(0);
          for (size_type j = 0; j < arg.nsrcs; ++j) {
            const T* src = src_ptrs[j];
            if (src != nullptr) sum += src[e];
          }
          out_ptr[e] = arg.accumulate ? out_ptr[e] + sum : sum;
        }
        SYNCTHREADS();
        if (!arg.resnorms.empty()) {
          const T norm = normf(out);
          if (is_team_lead()) {
            arg.resnorms[i] = norm;
            if (norm == T(0)) arg.out.set_state(i, SparsityState::ALLOCATED);
          }
        }
        SYNCTHREADS();
      }
    }

  } // namespace detail

  /**
   * Launches the batched sum for the members marshaled into slot.args/slot.offsets (offsets:
   * running sum of each member's allocated functions of out, `total` the last), after the
   * grouped copy of slot.extra_* (out's sparsity bytes, the zero-fill of resnorms).
   */
  template <typename T, Dimension NDIM>
  void submit_conv_sum_kernel_batched(
    detail::GroupedBatchPool<detail::ConvSumBatchArg<T, NDIM>>& pool,
    typename detail::GroupedBatchPool<detail::ConvSumBatchArg<T, NDIM>>::slot_t& slot,
    size_type total,
    ttg::device::Stream stream)
#if defined(MRA_HAVE_KERNEL_DEFINITIONS)
  {
    using arg_t = detail::ConvSumBatchArg<T, NDIM>;
    const size_type num_members = static_cast<size_type>(slot.args.size());
    detail::submit_grouped_copy<arg_t>(slot, num_members, slot.offsets.size(), pool.device_id, stream);
    if (total > 0) {
      const size_type grid_cap = detail::kernel_grid_cap(detail::conv_sum_kernel_batched<T, NDIM>, MAX_THREADS_PER_BLOCK, 0);
      const size_type grid_x = std::min<size_type>(total, grid_cap);
      CALL_KERNEL((detail::conv_sum_kernel_batched<T, NDIM>), grid_x, MAX_THREADS_PER_BLOCK, 0, stream,
                  (slot.dev_args, slot.dev_offsets, num_members, total));
    }
    checkSubmit();
    pool.mark_submitted(slot, stream);
  }
#else
  ;
#endif // MRA_HAVE_KERNEL_DEFINITIONS

  namespace detail {

    /** one contribution of a chunk of make_convolution (see ConvChunkWork) */
    template <typename T, Dimension NDIM>
    struct ConvChunkContribution {
      SparseTensorView<T, NDIM+1> f;                        // the source node's coefficients
      std::array<DenseTensorView<const T, 3>, NDIM> transr;
      std::array<DenseTensorView<const T, 3>, NDIM> transs;
      DenseTensorView<T, 4> opnorms;
      std::vector<SparsityState> sparsity;                  // f's non-zero functions, as sparsity bytes
      size_type n_nonzero = 0;
    };

    /**
     * What a chunk task (make_convolution's Apply) hands its batch leader: the contributions,
     * each convolved into its own slot of scratch memory, and the partial node (out) they are
     * summed into.
     */
    template <typename T, Dimension NDIM>
    struct ConvChunkWork {
      size_type N = 0;
      T tol = 0;
      std::array<bool, 2> at = {true, true};
      SparseTensorView<T, NDIM+1> empty_view;               // the (absent) accumulator of every contribution
      DenseTensorView<T, 1> no_norms;                       // empty: no norms of the slots
      std::vector<ConvChunkContribution<T, NDIM>> contribs;
      SparseTensorView<T, NDIM+1> out_view;
      std::vector<SparsityState> out_sparsity;              // out's sparsity bytes
      T* out_dev = nullptr;                                 // out's device buffer (where its sparsity bytes start)
      size_type out_nonzero = 0;
      /* a node's only chunk also adds the node's own shell-0 result (base) and computes the
       * norms of the final result */
      bool has_base = false;
      SparseTensorView<T, NDIM+1> base_view;
      bool has_norms = false;                               // the chunk is the node's only one
      DenseTensorView<T, 1> resnorms_view;                  // set iff has_norms (a default view is uninitialized)
      T* resnorms_dev = nullptr;
      T* resnorms_host = nullptr;                           // with results_via_slot(): where the norms go instead
    };

    /**
     * What a sum task (make_convolution's Sum) hands its batch leader: srcs are added into
     * out, and the norms of out's functions go to resnorms.
     */
    template <typename T, Dimension NDIM>
    struct ConvSumWork {
      size_type N = 0;
      std::vector<SparseTensorView<T, NDIM+1>> srcs;
      SparseTensorView<T, NDIM+1> out_view;
      std::vector<SparsityState> out_sparsity;
      T* out_dev = nullptr;
      size_type out_nonzero = 0;
      DenseTensorView<T, 1> resnorms_view;
      T* resnorms_dev = nullptr;
      T* resnorms_host = nullptr;                           // with results_via_slot(): where the norms go instead
    };

    /**
     * Whether the contributions of a chunk are added into its result atomically by the
     * convolution launch (MRA_TTG_CONV_ATOMIC, default 1), instead of each being convolved into
     * scratch memory of its own and summed by a second launch (0). The atomic additions make
     * the result depend on their order in the last bits; 0 is reproducible.
     */
    inline bool conv_chunk_atomic() {
      static const bool a = [] {
        const char* v = std::getenv("MRA_TTG_CONV_ATOMIC");
        return v == nullptr || v[0] == '\0' || std::string(v) != "0";
      }();
      return a;
    }

    /** values of T a scratch slot of N functions, n_nonzero of them allocated, occupies (aligned) */
    template <typename T, Dimension NDIM>
    inline size_type conv_chunk_slot_size(size_type N, size_type n_nonzero, size_type K) {
      constexpr size_type align = std::max<size_type>(MRA_BUFFER_ALIGNMENT / sizeof(T), 1);
      const size_type header = align_to_type<T>(N) / sizeof(T);
      const size_type twok_ndim = static_cast<size_type>(std::pow(2*K, NDIM));
      return (header + n_nonzero * twok_ndim + align - 1) / align * align;
    }

    /**
     * submit_conv_chunk_works with MRA_TTG_CONV_ATOMIC: one convolution launch adds every
     * contribution of every chunk into the chunk's result (zeroed by the launch's grouped
     * copy), without scratch memory for the contributions. A second launch, on the same
     * stream and so after every addition, adds a node's shell-0 result (base) and computes
     * the norms of a node's final result, for the chunks that have either.
     */
    template <typename T, Dimension NDIM>
    void submit_conv_chunk_works_atomic(
      ConvChunkWork<T, NDIM>* const* works,
      std::size_t num_works,
      GroupedBatchPool<ConvolutionBatchArg<T, NDIM>>& conv_pool,
      GroupedBatchPool<ConvSumBatchArg<T, NDIM>>& sum_pool,
      size_type K,
      const T fac,
      ttg::device::Stream stream)
    {
      const size_type twok_ndim = static_cast<size_type>(std::pow(2*K, NDIM));
      std::size_t num_contribs = 0, num_finish = 0;
      for (std::size_t w = 0; w < num_works; ++w) {
        num_contribs += works[w]->contribs.size();
        if (works[w]->has_base || works[w]->has_norms) ++num_finish;
      }

      auto& cslot = conv_pool.acquire(num_contribs, num_contribs + 1, 0);
      cslot.args.clear();
      cslot.offsets.clear();
      cslot.offsets.push_back(0);
      cslot.sparsity.clear();
      cslot.extra_dsts.clear();
      cslot.extra_srcs.clear();
      cslot.extra_sizes.clear();
      for (std::size_t w = 0; w < num_works; ++w) {
        auto& work = *works[w];
        if (work.out_dev == nullptr) throw std::runtime_error("convolution chunk: null result pointer");
        /* the result's sparsity, then its zeroed values (the grouped copy applies them in order) */
        cslot.extra_dsts.push_back(work.out_dev);
        cslot.extra_srcs.push_back(work.out_sparsity.data());
        cslot.extra_sizes.push_back(work.N);
        if (work.out_nonzero > 0) {
          /* the values follow the sparsity bytes, as in conv_chunk_slot_size */
          cslot.extra_dsts.push_back(work.out_dev + align_to_type<T>(work.N) / sizeof(T));
          cslot.extra_srcs.push_back(nullptr); // zero-fill
          cslot.extra_sizes.push_back(work.out_nonzero * twok_ndim * sizeof(T));
        }
        for (auto& c : work.contribs) {
          cslot.args.emplace_back(work.empty_view, c.f, work.out_view, work.no_norms, work.N,
                                  c.transr, c.transs, c.opnorms, work.tol, work.at);
          cslot.offsets.push_back(cslot.offsets.back() + c.n_nonzero);
        }
      }
      {
        BatchRange batch_range("convolution_chunk", num_contribs);
        submit_convolution_kernel_batched<T, NDIM>(conv_pool, cslot, cslot.offsets.back(), K, fac, stream, true);
      }
      if (num_finish == 0) return;

      auto& sslot = sum_pool.acquire(num_finish, num_finish + 1, 0);
      sslot.args.clear();
      sslot.offsets.clear();
      sslot.offsets.push_back(0);
      sslot.sparsity.clear();
      sslot.extra_dsts.clear();
      sslot.extra_srcs.clear();
      sslot.extra_sizes.clear();
      /* the norms of the final results go to the slot's pinned memory, see results_via_slot() */
      const bool slot_results = results_via_slot();
      if (slot_results) {
        std::size_t result_bytes = 0;
        for (std::size_t w = 0; w < num_works; ++w) {
          if (works[w]->has_norms) result_bytes += (works[w]->N * sizeof(T) + 15) / 16 * 16;
        }
        sum_pool.begin_results(sslot, result_bytes);
      }
      for (std::size_t w = 0; w < num_works; ++w) {
        auto& work = *works[w];
        if (!work.has_base && !work.has_norms) continue;
        ConvSumBatchArg<T, NDIM> sarg;
        rebind_view(sarg.out, work.out_view);
        if (work.has_norms && slot_results) {
          DenseTensorView<T, 1> slot_norms(sum_pool.template add_result<T>(sslot, work.resnorms_host, work.N, true),
                                           work.N);
          rebind_view(sarg.resnorms, slot_norms);
        } else {
          rebind_view(sarg.resnorms, work.has_norms ? work.resnorms_view : work.no_norms);
        }
        if (work.has_norms && !slot_results) {
          if (work.resnorms_dev == nullptr) throw std::runtime_error("convolution chunk: null norms pointer");
          sslot.extra_dsts.push_back(work.resnorms_dev);
          sslot.extra_srcs.push_back(nullptr); // zero-fill
          sslot.extra_sizes.push_back(work.N * sizeof(T));
        }
        sarg.n = work.N;
        sarg.accumulate = true;
        sarg.nsrcs = work.has_base ? 1 : 0;
        if (work.has_base) rebind_view(sarg.srcs[0], work.base_view);
        sslot.args.push_back(sarg);
        sslot.offsets.push_back(sslot.offsets.back() + work.out_nonzero);
      }
      BatchRange batch_range("convolution_sum", num_finish);
      submit_conv_sum_kernel_batched<T, NDIM>(sum_pool, sslot, sslot.offsets.back(), stream);
    }

    /**
     * Submits the chunks of `works`: every contribution is convolved by one batched
     * convolution launch into its slot of the sum pool's scratch memory (sized for the
     * launch, so it is held only until the launches completed), then one batched sum adds
     * each chunk's slots into its out. Works are split into groups whose slots fit in
     * scratch_cap_bytes (at least one work per group); each group has its own pair of launches.
     */
    template <typename T, Dimension NDIM>
    void submit_conv_chunk_works(
      ConvChunkWork<T, NDIM>* const* works,
      std::size_t num_works,
      GroupedBatchPoolRegistry<ConvolutionBatchArg<T, NDIM>>& conv_registry,
      GroupedBatchPoolRegistry<ConvSumBatchArg<T, NDIM>>& sum_registry,
      size_type K,
      const T fac,
      std::size_t scratch_cap_bytes)
    {
      const auto device = ttg::device::current_device();
      auto& conv_pool = conv_registry.get(device);
      auto& sum_pool = sum_registry.get(device);
      auto stream = ttg::device::current_stream();

      if (conv_chunk_atomic()) {
        submit_conv_chunk_works_atomic<T, NDIM>(works, num_works, conv_pool, sum_pool, K, fac, stream);
        return;
      }

      std::size_t w0 = 0;
      while (w0 < num_works) {
        /* the group [w0, w1) and its scratch */
        std::size_t w1 = w0;
        size_type scratch_values = 0;
        size_type num_contribs = 0;
        while (w1 < num_works) {
          size_type v = 0;
          for (const auto& c : works[w1]->contribs) v += conv_chunk_slot_size<T, NDIM>(works[w1]->N, c.n_nonzero, K);
          if (w1 > w0 && (scratch_values + v) * sizeof(T) > scratch_cap_bytes) break;
          scratch_values += v;
          num_contribs += works[w1]->contribs.size();
          ++w1;
        }
        const std::size_t ng = w1 - w0;

        auto& sslot = sum_pool.acquire(ng, ng + 1, 0);
        T* scratch = sum_pool.template ensure_scratch<T>(sslot, std::max<size_type>(scratch_values, 1));
        /* the norms of the final results go to the slot's pinned memory, see results_via_slot() */
        const bool slot_results = results_via_slot();
        if (slot_results) {
          std::size_t result_bytes = 0;
          for (std::size_t w = w0; w < w1; ++w) {
            if (works[w]->has_norms) result_bytes += (works[w]->N * sizeof(T) + 15) / 16 * 16;
          }
          sum_pool.begin_results(sslot, result_bytes);
        }

        /* convolve every contribution into its slot */
        auto& cslot = conv_pool.acquire(num_contribs, num_contribs + 1, 0);
        cslot.args.clear();
        cslot.offsets.clear();
        cslot.offsets.push_back(0);
        cslot.sparsity.clear();
        cslot.extra_dsts.clear();
        cslot.extra_srcs.clear();
        cslot.extra_sizes.clear();
        sslot.args.clear();
        sslot.offsets.clear();
        sslot.offsets.push_back(0);
        sslot.sparsity.clear();
        sslot.extra_dsts.clear();
        sslot.extra_srcs.clear();
        sslot.extra_sizes.clear();
        size_type offset = 0;
        for (std::size_t w = w0; w < w1; ++w) {
          auto& work = *works[w];
          ConvSumBatchArg<T, NDIM> sarg;
          rebind_view(sarg.out, work.out_view);
          if (work.has_norms && slot_results) {
            DenseTensorView<T, 1> slot_norms(sum_pool.template add_result<T>(sslot, work.resnorms_host, work.N, true),
                                             work.N);
            rebind_view(sarg.resnorms, slot_norms);
          } else {
            rebind_view(sarg.resnorms, work.has_norms ? work.resnorms_view : work.no_norms);
          }
          sarg.n = work.N;
          sarg.nsrcs = work.contribs.size() + (work.has_base ? 1 : 0);
          if (sarg.nsrcs > conv_sum_max_srcs) throw std::runtime_error("convolution: too many contributions in a chunk");
          if (work.has_base) rebind_view(sarg.srcs[work.contribs.size()], work.base_view);
          for (std::size_t j = 0; j < work.contribs.size(); ++j) {
            auto& c = work.contribs[j];
            T* slot_ptr = scratch + offset;
            offset += conv_chunk_slot_size<T, NDIM>(work.N, c.n_nonzero, K);
            SparseTensorView<T, NDIM+1> slot_view(slot_ptr, make_dims<NDIM+1>(work.N, 2*K));
            cslot.extra_dsts.push_back(slot_ptr);
            cslot.extra_srcs.push_back(c.sparsity.data());
            cslot.extra_sizes.push_back(work.N);
            cslot.args.emplace_back(work.empty_view, c.f, slot_view, work.no_norms, work.N,
                                    c.transr, c.transs, c.opnorms, work.tol, work.at);
            cslot.offsets.push_back(cslot.offsets.back() + c.n_nonzero);
            rebind_view(sarg.srcs[j], slot_view);
          }
          if (work.out_dev == nullptr || scratch == nullptr ||
              (work.has_norms && (slot_results ? work.resnorms_host == nullptr : work.resnorms_dev == nullptr))) {
            throw std::runtime_error("convolution chunk: null device pointer: out " + std::to_string(work.out_dev == nullptr) +
                                     " resnorms " + std::to_string(work.resnorms_dev == nullptr) +
                                     " scratch " + std::to_string(scratch == nullptr));
          }
          sslot.extra_dsts.push_back(work.out_dev);
          sslot.extra_srcs.push_back(work.out_sparsity.data());
          sslot.extra_sizes.push_back(work.N);
          if (work.has_norms && !slot_results) {
            sslot.extra_dsts.push_back(work.resnorms_dev);
            sslot.extra_srcs.push_back(nullptr); // zero-fill
            sslot.extra_sizes.push_back(work.N * sizeof(T));
          }
          sslot.args.push_back(sarg);
          sslot.offsets.push_back(sslot.offsets.back() + work.out_nonzero);
        }
        {
          BatchRange batch_range("convolution_chunk", num_contribs);
          submit_convolution_kernel_batched<T, NDIM>(conv_pool, cslot, cslot.offsets.back(), K, fac, stream);
        }
        {
          BatchRange batch_range("convolution_sum", ng);
          submit_conv_sum_kernel_batched<T, NDIM>(sum_pool, sslot, sslot.offsets.back(), stream);
        }
        w0 = w1;
      }
    }

    /** Submits the sums of `works` (make_convolution's Sum tasks) in one batched launch. */
    template <typename T, Dimension NDIM>
    void submit_conv_sum_works(
      ConvSumWork<T, NDIM>* const* works,
      std::size_t num_works,
      GroupedBatchPoolRegistry<ConvSumBatchArg<T, NDIM>>& sum_registry)
    {
      const auto device = ttg::device::current_device();
      auto& pool = sum_registry.get(device);
      auto& slot = pool.acquire(num_works, num_works + 1, 0);
      slot.args.clear();
      slot.offsets.clear();
      slot.offsets.push_back(0);
      slot.sparsity.clear();
      slot.extra_dsts.clear();
      slot.extra_srcs.clear();
      slot.extra_sizes.clear();
      /* the norms of the results go to the slot's pinned memory, see results_via_slot() */
      const bool slot_results = results_via_slot();
      if (slot_results) {
        std::size_t result_bytes = 0;
        for (std::size_t w = 0; w < num_works; ++w) result_bytes += (works[w]->N * sizeof(T) + 15) / 16 * 16;
        pool.begin_results(slot, result_bytes);
      }
      for (std::size_t w = 0; w < num_works; ++w) {
        auto& work = *works[w];
        if (work.srcs.size() > conv_sum_max_srcs) throw std::runtime_error("convolution: too many partial sums of a node");
        ConvSumBatchArg<T, NDIM> arg;
        rebind_view(arg.out, work.out_view);
        if (slot_results) {
          DenseTensorView<T, 1> slot_norms(pool.template add_result<T>(slot, work.resnorms_host, work.N, true), work.N);
          rebind_view(arg.resnorms, slot_norms);
        } else {
          rebind_view(arg.resnorms, work.resnorms_view);
        }
        arg.n = work.N;
        arg.nsrcs = work.srcs.size();
        for (std::size_t j = 0; j < work.srcs.size(); ++j) rebind_view(arg.srcs[j], work.srcs[j]);
        T* const norms_dst = slot_results ? work.resnorms_host : work.resnorms_dev;
        if (work.out_dev == nullptr || norms_dst == nullptr) {
          throw std::runtime_error("convolution sum: null pointer: out " + std::to_string(work.out_dev == nullptr) +
                                   " resnorms " + std::to_string(norms_dst == nullptr));
        }
        slot.extra_dsts.push_back(work.out_dev);
        slot.extra_srcs.push_back(work.out_sparsity.data());
        slot.extra_sizes.push_back(work.N);
        if (!slot_results) {
          slot.extra_dsts.push_back(work.resnorms_dev);
          slot.extra_srcs.push_back(nullptr); // zero-fill
          slot.extra_sizes.push_back(work.N * sizeof(T));
        }
        slot.args.push_back(arg);
        slot.offsets.push_back(slot.offsets.back() + work.out_nonzero);
      }
      BatchRange batch_range("convolution_sum", num_works);
      submit_conv_sum_kernel_batched<T, NDIM>(pool, slot, slot.offsets.back(), ttg::device::current_stream());
    }

  } // namespace detail
#endif // !MRA_ENABLE_HOST

#if defined(MRA_ENABLE_EXPLICIT_INSTANTIATION)
  /* explicit instantiation */
  extern template
  void submit_convolution_kernel<double, 3>(
    Key<3> key,
    Key<3> displacement,
    size_type K,
    size_type N,
    size_type n_nonzero,
    const double fac,
    const double tol,
    const SparseTensorView<double, 3+1>& in,
    const SparseTensorView<double, 3+1>& contribution,
    SparseTensorView<double, 3+1>& result,
    SparseTensorView<double, 1>& resnorms,
    const std::array<SparseTensorView<double, 3>, 3>& transr,
    const std::array<SparseTensorView<double, 3>, 3>& transs,
    const DenseTensorView<double, 4>& opnorms,
    const std::array<bool, 2>& at,
    double* tmp,
    ttg::device::Stream stream);

#ifndef MRA_ENABLE_HOST
  extern template
  void submit_convolution_kernel_batched<double, 3>(
    detail::GroupedBatchPool<detail::ConvolutionBatchArg<double, 3>>& pool,
    typename detail::GroupedBatchPool<detail::ConvolutionBatchArg<double, 3>>::slot_t& slot,
    size_type total_nonzero,
    size_type K,
    const double fac,
    ttg::device::Stream stream,
    bool atomic_out);

  extern template
  void submit_conv_sum_kernel_batched<double, 3>(
    detail::GroupedBatchPool<detail::ConvSumBatchArg<double, 3>>& pool,
    typename detail::GroupedBatchPool<detail::ConvSumBatchArg<double, 3>>::slot_t& slot,
    size_type total,
    ttg::device::Stream stream);
#endif // !MRA_ENABLE_HOST

#endif // MRA_ENABLE_EXPLICIT_INSTANTIATION

} // namespace mra

#endif // MRA_KERNELS_CONVOLUTION_H
