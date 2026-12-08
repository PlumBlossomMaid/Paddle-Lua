// autograd.cc -- autograd entry points for the C ABI layer.
// Stage: P1 / M1 (WORKPLAN 2.1.4). Follows tensor.cc (layout.md sec.3).
//
// Design: docs/migration/plan/modules/01-c-abi.md sec.3.3 group 4.
// Every Paddle symbol below was read from $PADDLE_ROOT sources
// (E:\code\Paddle, branch windows_dataloader_multiprocess, v3.5.0):
//   paddle/fluid/eager/backward.h:26-31          egr::Backward signature
//   paddle/fluid/eager/utils.h:123               EagerUtils::autograd_meta
//   paddle/fluid/eager/utils.h:149               EagerUtils::nullable_autograd_meta
//   paddle/fluid/eager/autograd_meta.h:71        AutogradMeta::Grad
//   paddle/fluid/eager/autograd_meta.h:118       AutogradMeta::StopGradient
//   paddle/fluid/eager/autograd_meta.h:122       AutogradMeta::SetStopGradient
//   paddle/fluid/eager/utils.h:133/134           EagerUtils::grad_node / mutable_grad
//   paddle/fluid/eager/utils.h:158/184           EagerUtils::unsafe_autograd_meta / IsLeafTensor
//   paddle/fluid/eager/autograd_meta.h:82        AutogradMeta::MutableGrad
//   paddle/fluid/eager/autograd_meta.h:126/128   AutogradMeta::Persistable / SetPersistable
//   paddle/fluid/eager/autograd_meta.h:159       stop_gradient_{-1} default (reports stop)
//   paddle/fluid/eager/accumulation/accumulation_node.h:90  GradNodeAccumulation::SetFakeEmpty
//   paddle/fluid/eager/accumulation/accumulation_node.h:28  GradNodeAccumulation ctor
//   paddle/fluid/eager/grad_node_info.h:281/287   GradNodeBase::RegisterGradientHook / RemoveGradientHook
//   paddle/fluid/eager/hooks.h:29/34             egr::TensorHook / CppTensorHook
//   paddle/fluid/pybind/eager_method.cc:2239      tensor_register_grad_hook (reference impl)
//   paddle/phi/api/include/tensor.h:418/425      Tensor::impl() / set_impl()
//   paddle/phi/api/include/tensor.h:463/472      Tensor::name() / set_name()
//   paddle/phi/core/dense_tensor.inl:73          DenseTensor::MoveMemoryHolder
//   paddle/phi/core/selected_rows.h:52/60        SelectedRows::mutable_value / mutable_rows
//   paddle/phi/backends/context_pool.h:78/80/90  DeviceContextPool::Instance / Get
//   paddle/phi/kernels/funcs/math_function.h:77  phi::funcs::set_constant
//   paddle/fluid/pybind/eager_method.cc:1066      tensor_clear_gradient (reference impl)
//   paddle/fluid/pybind/eager_method.cc:1441      tensor_method_detach (reference impl)
// Reference usage (proven by M0 smoke, T-M0-14): tools/smoke/smoke_strided_slice.cc

#include <vector>

#include "paddle/fluid/eager/accumulation/accumulation_node.h"
#include "paddle/fluid/eager/api/utils/global_utils.h"
#include "paddle/fluid/eager/autograd_meta.h"
#include "paddle/fluid/eager/backward.h"
#include "paddle/fluid/eager/grad_node_info.h"
#include "paddle/fluid/eager/hooks.h"
#include "paddle/fluid/eager/utils.h"
#include "paddle/phi/backends/context_pool.h"
#include "paddle/phi/core/dense_tensor.h"
#include "paddle/phi/core/selected_rows.h"
#include "paddle/phi/kernels/funcs/math_function.h"

#include "capi_impl.h"

extern "C" {

pd_status pd_backward(const pd_tensor* tensors,
                      int ntensors,
                      const pd_tensor* grad_tensors,
                      int ngrad_tensors,
                      int retain_graph) {
  PD_GUARD_BEGIN;
  if (tensors == nullptr || ntensors <= 0) {
    pd_set_error(PD_INVALID_ARG, "tensors empty");
    return PD_INVALID_ARG;
  }
  std::vector<paddle::Tensor> vec;
  vec.reserve(static_cast<size_t>(ntensors));
  for (int i = 0; i < ntensors; ++i) {
    if (tensors[i] == nullptr) {
      pd_set_error(PD_INVALID_ARG, "tensors[i] is null");
      return PD_INVALID_ARG;
    }
    vec.push_back(reinterpret_cast<const pd_tensor_t*>(tensors[i])->value);
  }
  // backward.h:26-31 -- Backward(tensors, grad_tensors, retain_graph,
  // create_graph=false). Empty grad_tensors => Paddle seeds ones.
  std::vector<paddle::Tensor> gvec;
  gvec.reserve(static_cast<size_t>(ngrad_tensors));
  for (int i = 0; i < ngrad_tensors; ++i) {
    if (grad_tensors[i] == nullptr) {
      pd_set_error(PD_INVALID_ARG, "grad_tensors[i] is null");
      return PD_INVALID_ARG;
    }
    gvec.push_back(
        reinterpret_cast<const pd_tensor_t*>(grad_tensors[i])->value);
  }
  egr::Backward(vec, gvec, retain_graph != 0, false);
  return PD_OK;
  PD_GUARD_END(PD_ERROR);
}

pd_status pd_grad(const pd_tensor* tensors,
                  int ntensors,
                  const pd_tensor* inputs,
                  int ninputs,
                  const pd_tensor* grad_tensors,
                  int ngrad_tensors,
                  int retain_graph,
                  int create_graph,
                  int only_inputs,
                  int allow_unused,
                  pd_tensor* out_grads,
                  int nout) {
  PD_GUARD_BEGIN;
  if (tensors == nullptr || ntensors <= 0) {
    pd_set_error(PD_INVALID_ARG, "tensors empty");
    return PD_INVALID_ARG;
  }
  if (inputs == nullptr || ninputs <= 0) {
    pd_set_error(PD_INVALID_ARG, "inputs empty");
    return PD_INVALID_ARG;
  }
  if (out_grads == nullptr || nout < ninputs) {
    pd_set_error(PD_INVALID_ARG, "out_grads too small");
    return PD_INVALID_ARG;
  }
  std::vector<paddle::Tensor> tvec, ivec, gvec;
  tvec.reserve(static_cast<size_t>(ntensors));
  for (int i = 0; i < ntensors; ++i) {
    if (tensors[i] == nullptr) {
      pd_set_error(PD_INVALID_ARG, "tensors[i] is null");
      return PD_INVALID_ARG;
    }
    tvec.push_back(reinterpret_cast<const pd_tensor_t*>(tensors[i])->value);
  }
  ivec.reserve(static_cast<size_t>(ninputs));
  for (int i = 0; i < ninputs; ++i) {
    if (inputs[i] == nullptr) {
      pd_set_error(PD_INVALID_ARG, "inputs[i] is null");
      return PD_INVALID_ARG;
    }
    ivec.push_back(reinterpret_cast<const pd_tensor_t*>(inputs[i])->value);
  }
  gvec.reserve(static_cast<size_t>(ngrad_tensors));
  for (int i = 0; i < ngrad_tensors; ++i) {
    if (grad_tensors[i] == nullptr) {
      pd_set_error(PD_INVALID_ARG, "grad_tensors[i] is null");
      return PD_INVALID_ARG;
    }
    gvec.push_back(reinterpret_cast<const pd_tensor_t*>(grad_tensors[i])->value);
  }
  // backward.h:31-40 -- Grad(tensors, inputs, grad_tensors, retain_graph,
  // create_graph, only_inputs, allow_unused, no_grad_vars, dump_path).
  std::vector<paddle::Tensor> grads = egr::Grad(
      tvec, ivec, gvec, retain_graph != 0, create_graph != 0,
      only_inputs != 0, allow_unused != 0, {}, "");
  for (size_t i = 0; i < grads.size() && i < static_cast<size_t>(nout);
       ++i) {
    // Caller owns each new shell over the grad tensor's storage.
    out_grads[i] = reinterpret_cast<pd_tensor>(new pd_tensor_t{grads[i]});
  }
  return PD_OK;
  PD_GUARD_END(PD_ERROR);
}

int pd_has_grad(void) {
  PD_GUARD_BEGIN;
  // global_utils.h:75 -- egr::Controller::Instance().HasGrad() (this is
  // what core._has_grad binds to, imperative.cc:641).
  return egr::Controller::Instance().HasGrad() ? 1 : 0;
  PD_GUARD_END(1);
}

void pd_set_has_grad(int has_grad) {
  PD_GUARD_BEGIN;
  // global_utils.h:77 -- SetHasGrad(bool) (imperative.cc:642 _set_has_grad).
  egr::Controller::Instance().SetHasGrad(has_grad != 0);
  return;
  PD_GUARD_END_VOID;
}

int pd_tensor_get_stop_gradient(const pd_tensor t) {
  PD_GUARD_BEGIN;
  if (t == nullptr) return 1;
  egr::AutogradMeta* meta = egr::EagerUtils::nullable_autograd_meta(
      reinterpret_cast<const pd_tensor_t*>(t)->value);  // utils.h:149
  if (meta == nullptr) return 1;  // no meta => stop by default
  return meta->StopGradient() ? 1 : 0;  // autograd_meta.h:118
  PD_GUARD_END(1);
}

pd_status pd_tensor_set_stop_gradient(pd_tensor t, int stop) {
  PD_GUARD_BEGIN;
  if (t == nullptr) {
    pd_set_error(PD_INVALID_ARG, "tensor is null");
    return PD_INVALID_ARG;
  }
  // utils.h:123 -- EagerUtils::autograd_meta(Tensor*) creates meta if absent
  // (only leaves need explicit false; smoke_strided_slice.cc does exactly
  // this before Backward). autograd_meta.h:122 -- SetStopGradient(bool).
  egr::EagerUtils::autograd_meta(
      &reinterpret_cast<pd_tensor_t*>(t)->value)
      ->SetStopGradient(stop != 0);
  return PD_OK;
  PD_GUARD_END(PD_ERROR);
}

pd_tensor pd_tensor_grad(const pd_tensor t) {
  PD_GUARD_BEGIN;
  if (t == nullptr) return nullptr;
  egr::AutogradMeta* meta = egr::EagerUtils::nullable_autograd_meta(
      reinterpret_cast<const pd_tensor_t*>(t)->value);  // utils.h:149
  if (meta == nullptr) return nullptr;
  const paddle::Tensor& g = meta->Grad();  // autograd_meta.h:71
  if (!g.initialized()) return nullptr;    // no grad accumulated yet
  // New shell sharing the grad tensor's storage; caller owns & frees.
  return reinterpret_cast<pd_tensor>(new pd_tensor_t{g});
  PD_GUARD_END(nullptr);
}

pd_tensor pd_tensor_detach(const pd_tensor t) {
  PD_GUARD_BEGIN;
  if (t == nullptr) {
    pd_set_error(PD_INVALID_ARG, "tensor is null");
    return nullptr;
  }
  const paddle::Tensor& src = reinterpret_cast<const pd_tensor_t*>(t)->value;
  if (!src.defined()) {
    pd_set_error(PD_INVALID_ARG, "detach() on an uninitialized tensor");
    return nullptr;
  }
  // eager_method.cc:1441-1469 -- the detached tensor shares the impl
  // (zero-copy), keeps the name, and gets a FRESH autograd meta that only
  // copies Persistable. A fresh meta has stop_gradient_ == -1
  // (autograd_meta.h:159), which reports stop_gradient=true -- i.e. no
  // gradient propagation, exactly like Python's Tensor.detach().
  paddle::Tensor out;
  out.set_impl(src.impl());   // tensor.h:425
  out.set_name(src.name());   // tensor.h:472
  egr::AutogradMeta* src_meta = egr::EagerUtils::autograd_meta(
      const_cast<paddle::Tensor*>(&src));  // utils.h:123 (creates if absent)
  egr::AutogradMeta* meta = egr::EagerUtils::autograd_meta(&out);
  meta->SetPersistable(src_meta->Persistable());  // autograd_meta.h:128
  return reinterpret_cast<pd_tensor>(new pd_tensor_t{std::move(out)});
  PD_GUARD_END(nullptr);
}

pd_status pd_tensor_clear_gradient(pd_tensor t, int set_to_zero) {
  PD_GUARD_BEGIN;
  if (t == nullptr) {
    pd_set_error(PD_INVALID_ARG, "tensor is null");
    return PD_INVALID_ARG;
  }
  paddle::Tensor& target = reinterpret_cast<pd_tensor_t*>(t)->value;
  // eager_method.cc:1066-1140 -- leaf grads live on the accumulation node
  // (mutable_grad), non-leaf grads on the tensor's own meta.
  bool is_leaf = egr::EagerUtils::IsLeafTensor(target);  // utils.h:184
  paddle::Tensor* grad = nullptr;
  if (is_leaf) {
    grad = egr::EagerUtils::mutable_grad(target);  // utils.h:134
    if (grad == nullptr) {
      pd_set_error(PD_ERROR, "detected nullptr grad in autograd meta");
      return PD_ERROR;
    }
  } else {
    grad = egr::EagerUtils::unsafe_autograd_meta(target)  // utils.h:158
               ->MutableGrad();                          // autograd_meta.h:82
  }
  if (!grad->impl()) return PD_OK;  // nothing accumulated yet
  if (grad->is_selected_rows()) {   // tensor.h:262
    auto selected_rows =
        std::dynamic_pointer_cast<phi::SelectedRows>(grad->impl());
    if (selected_rows->mutable_value()->IsInitialized()) {  // selected_rows.h:52
      selected_rows->mutable_rows()->clear();               // selected_rows.h:60
      selected_rows->mutable_value()->clear();
    }
  } else if (grad->is_dense_tensor()) {  // tensor.h:248
    if (!grad->initialized()) return PD_OK;
    auto* grad_t = static_cast<phi::DenseTensor*>(grad->impl().get());
    if (set_to_zero != 0) {
      // context_pool.h:90 -- the same DeviceContextPool the pybind path uses;
      // math_function.h:77 set_constant zeroes the dense buffer in place.
      auto* dev_ctx =
          phi::DeviceContextPool::Instance().Get(grad_t->place());
      phi::funcs::set_constant(*dev_ctx, grad_t, 0.0f);
      if (is_leaf) {
        // accumulation_node.h:90 -- mark the leaf accumulation fake-empty
        // after a manual zero, matching eager_method.cc:1114-1116.
        std::static_pointer_cast<egr::GradNodeAccumulation>(
            egr::EagerUtils::grad_node(target))  // utils.h:133
            ->SetFakeEmpty(true);
      }
    } else {
      grad_t->MoveMemoryHolder();  // dense_tensor.inl:73
    }
  } else {
    pd_set_error(PD_ERROR,
                 "clear_gradient: unsupported gradient tensor layout");
    return PD_ERROR;
  }
  return PD_OK;
  PD_GUARD_END(PD_ERROR);
}

int64_t pd_tensor_register_grad_hook(pd_tensor t,
                                     pd_tensor_hook_fn fn,
                                     void* user_data) {
  PD_GUARD_BEGIN;
  if (t == nullptr || fn == nullptr) {
    pd_set_error(PD_INVALID_ARG, "tensor/fn is null");
    return -1;
  }
  paddle::Tensor& target = reinterpret_cast<pd_tensor_t*>(t)->value;
  // eager_method.cc:2244-2270 -- a hook needs a live autograd meta that is
  // NOT stop-grad (Python: "Cannot register hook on a tensor that stop
  // gradient."). A leaf with no node yet gets a GradNodeAccumulation.
  egr::AutogradMeta* meta = egr::EagerUtils::nullable_autograd_meta(target);
  if (meta == nullptr || meta->StopGradient()) {
    pd_set_error(PD_ERROR,
                 "Cannot register hook on a tensor that stop gradient.");
    return -1;
  }
  // hooks.h:34 -- CppTensorHook wraps a std::function; the callback owns
  // the incoming shell and returns a NEW shell (or NULL = unchanged).
  auto hook = std::make_shared<egr::CppTensorHook>(
      [fn, user_data](const paddle::Tensor& var) -> paddle::Tensor {
        pd_tensor shell = reinterpret_cast<pd_tensor>(new pd_tensor_t{var});
        pd_tensor ret = fn(shell, user_data);
        if (ret == nullptr) return var;  // Python None: keep the gradient
        paddle::Tensor out = reinterpret_cast<pd_tensor_t*>(ret)->value;
        pd_tensor_free(ret);
        return out;
      });
  if (egr::EagerUtils::IsLeafTensor(target)) {  // utils.h:184
    if (!meta->GetMutableGradNode()) {          // autograd_meta.h:97
      meta->SetGradNode(                        // autograd_meta.h:86
          std::make_shared<egr::GradNodeAccumulation>(target));
    }
  }
  std::shared_ptr<egr::GradNodeBase> node =
      egr::EagerUtils::grad_node(target);  // utils.h:133
  if (node == nullptr) {
    pd_set_error(PD_ERROR, "tensor has no grad node");
    return -1;
  }
  auto rank = meta->OutRankInfo();
  return node->RegisterGradientHook(rank.first, rank.second,
                                    std::move(hook));  // grad_node_info.h:281
  PD_GUARD_END(-1);
}

pd_status pd_tensor_remove_grad_hook(pd_tensor t, int64_t hook_id) {
  PD_GUARD_BEGIN;
  if (t == nullptr) {
    pd_set_error(PD_INVALID_ARG, "tensor is null");
    return PD_INVALID_ARG;
  }
  std::shared_ptr<egr::GradNodeBase> node =
      egr::EagerUtils::grad_node(reinterpret_cast<pd_tensor_t*>(t)->value);
  if (node != nullptr) {
    node->RemoveGradientHook(hook_id);  // grad_node_info.h:287 (false = no-op)
  }
  return PD_OK;
  PD_GUARD_END(PD_ERROR);
}

// Reference: paddle/fluid/pybind/eager_method.cc:978-993 (tensor_retain_grads)
// + paddle/fluid/eager/api/utils/hook_utils.cc:55-95 (RetainGradForTensor,
// whose TEST_API is NOT exported in release builds -- 2026-12-08, so the
// ~15 lines are replicated against the exported pieces: EagerUtils,
// AutogradMeta::RetainGrads/SetRetainGrads/WeakGrad, GradNodeBase::
// RegisterGradientHook). Semantics: leaf tensors always retain (no-op);
// non-leaf tensors get a node hook that copies the incoming gradient
// into their own grad slot, so t.grad is populated after backward.
// No-op when autograd is not recording (Controller::HasGrad, global_utils.h:75).
pd_status pd_tensor_retain_grads(pd_tensor t) {
  PD_GUARD_BEGIN;
  if (t == nullptr) {
    pd_set_error(PD_INVALID_ARG, "tensor is null");
    return PD_INVALID_ARG;
  }
  paddle::Tensor& target = reinterpret_cast<pd_tensor_t*>(t)->value;
  if (!egr::Controller::Instance().HasGrad()) {  // global_utils.h:75
    return PD_OK;
  }
  egr::AutogradMeta* meta = egr::EagerUtils::autograd_meta(&target);  // utils.h:123
  if (meta == nullptr) {
    pd_set_error(PD_ERROR, "tensor has no autograd meta");
    return PD_ERROR;
  }
  if (!meta->GetMutableGradNode()) {  // autograd_meta.h:97
    meta->SetGradNode(                // autograd_meta.h:86
        std::make_shared<egr::GradNodeAccumulation>(target));
  }
  if (egr::EagerUtils::IsLeafTensor(target)) return PD_OK;  // utils.h:184
  if (meta->RetainGrads()) return PD_OK;                     // autograd_meta.h:130
  meta->SetRetainGrads(true);                                // autograd_meta.h:132
  std::weak_ptr<paddle::Tensor> weak = meta->WeakGrad();     // autograd_meta.h:84
  auto hook = std::make_shared<egr::CppTensorHook>(  // hooks.h:34
      [weak](const paddle::Tensor& in) -> paddle::Tensor {
        auto slot = weak.lock();
        if (slot == nullptr || !in.defined()) return paddle::Tensor();
        // hook_utils.cc:86-89: copy impl (and autograd meta) into the
        // tensor's own grad slot.
        slot->set_impl(in.impl());                            // tensor.h:425
        slot->set_autograd_meta(in.mutable_autograd_meta());  // tensor.h:621
        return *slot;
      });
  std::shared_ptr<egr::GradNodeBase> node =
      egr::EagerUtils::grad_node(target);  // utils.h:133
  if (node == nullptr) {
    pd_set_error(PD_ERROR, "tensor has no grad node");
    return PD_ERROR;
  }
  auto rank = meta->OutRankInfo();  // autograd_meta.h:110
  node->RegisterGradientHook(rank.first, rank.second,
                             std::move(hook));  // grad_node_info.h:281
  return PD_OK;
  PD_GUARD_END(PD_ERROR);
}

}  // extern "C"