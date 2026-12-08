/*
 * paddle_c.h -- paddle-lua C ABI layer (the only public header of csrc/capi)
 *
 * Design: docs/migration/plan/modules/01-c-abi.md
 * Stage: P1 / M1 (WORKPLAN 2.1.1)
 *
 * Hard constraints (01-c-abi.md sec.1/3/4):
 *   1. This file is plain C (C99). It must stay free of C++ keywords:
 *      acceptance is a keyword-scan of this file returning zero hits.
 *   2. No C99 bool (LuaJIT FFI is picky). Use int, 0/1 (01-c-abi.md sec.4).
 *   3. No struct in the ABI. Pass shape as (ptr, n) pair (sec.4).
 *   4. pd_dtype integer values MUST match phi::DataType one-to-one; a
 *      static_assert table in paddle_c.cc catches drift at compile time.
 *
 * Ownership rule (01-c-abi.md sec.3.1):
 *   Every function returning a new pd_tensor / pd_place transfers ownership
 *   to the caller, who must call the matching _free. No borrowed returns.
 */

#ifndef PADDLE_C_H
#define PADDLE_C_H

/* Standard C headers only (int64_t, size_t, NULL). This file is consumed
 * by C99 compilers and by sol2 C++ TUs alike; these are always available. */
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------------ */
/* Error handling (01-c-abi.md sec.3.2)                               */
/* ------------------------------------------------------------------ */

typedef enum {
  PD_OK = 0,
  PD_ERROR = 1,
  PD_OOM = 2,
  PD_INVALID_ARG = 3
} pd_status;

/* Thread-local (NOT a global buffer -- Lanes will call these in parallel,
 * P13). Valid until the next pd_* call. */
pd_status    pd_last_status(void);
const char*  pd_last_error(void);

/* ------------------------------------------------------------------ */
/* dtype (01-c-abi.md sec.3.4)                                        */
/* ------------------------------------------------------------------ */

/* Mirrors the enum in paddle/phi/common/data_type.h, values 1:1
 * (data_type.h:43-81, read 2026-10-24):
 *   UNDEFINED=0, BOOL, UINT8, INT8, UINT16, INT16, UINT32, INT32,
 *   UINT64, INT64, FLOAT32, FLOAT64, COMPLEX64, COMPLEX128, PSTRING,
 *   FLOAT16, BFLOAT16, FLOAT8_E4M3FN, FLOAT8_E5M2, NUM_DATA_TYPES.
 * NUM_DATA_TYPES (upstream data_type.h:79) is a sentinel, not exported. */
typedef enum {
  PD_DTYPE_UNDEFINED = 0,
  PD_DTYPE_BOOL,
  PD_DTYPE_UINT8,
  PD_DTYPE_INT8,
  PD_DTYPE_UINT16,
  PD_DTYPE_INT16,
  PD_DTYPE_UINT32,
  PD_DTYPE_INT32,
  PD_DTYPE_UINT64,
  PD_DTYPE_INT64,
  PD_DTYPE_FLOAT32,
  PD_DTYPE_FLOAT64,
  PD_DTYPE_COMPLEX64,
  PD_DTYPE_COMPLEX128,
  PD_DTYPE_PSTRING,
  PD_DTYPE_FLOAT16,
  PD_DTYPE_BFLOAT16,
  PD_DTYPE_FLOAT8_E4M3FN,
  PD_DTYPE_FLOAT8_E5M2,
  PD_DTYPE__NUM   /* count sentinel, not aligned with upstream */
} pd_dtype;

/* ------------------------------------------------------------------ */
/* Handles (01-c-abi.md sec.3.1)                                      */
/* ------------------------------------------------------------------ */

/* pd_tensor wraps a heap paddle::Tensor* (see tensor.cc).
 * pd_place wraps a heap phi::Place* (see device.cc, 2.1.6).
 *
 * Typedefs come BEFORE the place/lifetime declarations below: the C ABI
 * functions reference these handle types, and C needs them declared first. */

typedef struct pd_tensor_s*  pd_tensor;
typedef struct pd_place_s*   pd_place;

/* ------------------------------------------------------------------ */
/* place / device (01-c-abi.md sec.3.4)                              */
/* ------------------------------------------------------------------ */

/* No pd_place struct in the ABI (sec.4). A place is the pair
 * (device kind, device index); CPU always uses index 0.
 *
 * Kinds mirror paddle/phi/common/place.h AllocationType (place.h:32-43):
 *   UNDEFINED=0, CPU=1, GPU=2(CUDA), GPUPINNED=3, XPU=4, XPUPINNED=5,
 *   IPU=7, CUSTOM=9. MLU/NPU are NOT in upstream's enum, so they are not
 * represented here either. */
typedef enum {
  PD_PLACE_CPU = 0,
  PD_PLACE_CUDA,
  PD_PLACE_CUDAPINNED,
  PD_PLACE_XPU,
  PD_PLACE_XPUPINNED,
  PD_PLACE_IPU,
  PD_PLACE_CUSTOM
} pd_place_kind;

/* Creates a place handle. Caller owns it; must call pd_place_free. */
pd_place   pd_place_new(pd_place_kind kind, int index);
void       pd_place_free(pd_place p);

/* ------------------------------------------------------------------ */
/* Group 1: lifetime (6 fns, 01-c-abi.md sec.3.3)                     */
/* ------------------------------------------------------------------ */

/* Empty tensor (no data allocated). */
pd_tensor  pd_tensor_new_empty(pd_place place);

/* Create by COPYING host data (a copy, never a borrow -- sec.4: data()
 * pointers must not be held long-term). A non-CPU place stages through a
 * CPU fill + copy_to: host bytes can never be memcpy'd straight onto a
 * device buffer. */
pd_tensor  pd_tensor_from_host_buffer(pd_place place,
                                      const int64_t* dims, int ndim,
                                      int dtype,
                                      const void* data, size_t nbytes);

/* Release. Underlying memory lifetime is decided by refcounting
 * (sec.4: pd_tensor owns only the outer shell). */
void       pd_tensor_free(pd_tensor t);

/* Deep copy (dst device = place; blocking=0 => caller syncs device). */
pd_tensor  pd_tensor_clone(const pd_tensor t, pd_place place, int blocking);

/* New shell handle SHARING the same underlying storage (paddle::Tensor is
 * value-semantics: its copy ctor shares the TensorBase, sec.4 note 1).
 * Use it to hand the same tensor to Lua more than once; the caller owns the
 * returned handle and must free it. This is NOT a deep copy. */
pd_tensor  pd_tensor_retain(const pd_tensor t);

/* ------------------------------------------------------------------ */
/* Group 2: metadata (10 fns)                                         */
/* ------------------------------------------------------------------ */

/* All getters tolerate t==NULL: return 0/NULL instead of crashing
 * (plain C has no exceptions to lean on). */

int        pd_tensor_ndim(const pd_tensor t);
int64_t    pd_tensor_numel(const pd_tensor t);       /* element count */
int        pd_tensor_dtype(const pd_tensor t);       /* pd_dtype; 0=UNDEFINED */
/* Writes shape into caller buffer (capacity ndim_out); returns actual rank.
 * ndim_out==0 or dims==NULL => query only (two-phase pattern). */
int        pd_tensor_shape(const pd_tensor t, int64_t* dims, int ndim_out);
int        pd_tensor_is_contiguous(const pd_tensor t);   /* 0/1 */
/* Unpacks place: *kind gets pd_place_kind, *index gets device id. */
void       pd_tensor_place(const pd_tensor t, int* kind, int* index);

/* Debugging name (paddle::Tensor::name / set_name, phi tensor.h:463/472).
 * Two-phase read, same pattern as pd_tensor_shape: name==NULL or bufsz==0
 * returns the length (excluding NUL); otherwise copies and NUL-terminates
 * into buf (capacity bufsz >= len+1) and returns the length. <0 => error
 * (status set). A null tensor reads as the empty name (0). */
int        pd_tensor_name(const pd_tensor t, char* buf, int bufsz);
pd_status  pd_tensor_set_name(pd_tensor t, const char* name);

/* ------------------------------------------------------------------ */
/* Group 3: data movement (8 fns)                                     */
/* ------------------------------------------------------------------ */

/* Cross-device copy (semantics = paddle::Tensor::copy_to, tensor.h:492). */
pd_tensor  pd_tensor_copy_to(const pd_tensor t, pd_place place, int blocking);

/* Deep-copy src's data INTO dst's EXISTING storage: dst keeps its handle
 * identity, autograd meta and place -- exactly Python's in-place
 * parameter update (_C_ops.sgd_/adam_ write ParamOut back into Param,
 * 10-optimizer.md sec.4). Source: tensor.h:510 Tensor::copy_ /
 * tensor_method.cc:98. Requires dtype / tensor-type / place to match
 * (tensor_method.cc:106-118); failure sets the status slot. */
pd_status  pd_tensor_copy_from(pd_tensor dst, const pd_tensor src);

/* Copy back to host buffer: caller allocates (capacity >=
 * numel * dtype_size). Returns bytes written; <0 => error (status set). */
int64_t    pd_tensor_to_host_buffer(const pd_tensor t, void* data, size_t nbytes);

/* dtype size in bytes (table lookup, no tensor needed). 0 on failure. */
size_t     pd_dtype_sizeof(int dtype);

/* ------------------------------------------------------------------ */
/* Group 4: autograd (8 fns; main impl 2.1.4)                         */
/* ------------------------------------------------------------------ */

/* Backward pass (tensors = leaf list to compute grads for;
 * grad_tensors seeds the initial gradients (empty = all ones);
 * retain_graph keeps the graph alive. Impl: evaluate Backward()
 * (01-c-abi.md sec.2, eager/backward.h:25). */
pd_status  pd_backward(const pd_tensor* tensors, int ntensors,
                       const pd_tensor* grad_tensors, int ngrad_tensors,
                       int retain_graph);

/* Grad() -- compute grads of `inputs` w.r.t. `tensors` WITHOUT
 * accumulating onto .grad (backward.h:31-40). Caller allocates out_grads
 * (capacity nout >= ninputs); each slot gets a NEW pd_tensor the caller
 * owns (free it), or NULL when that input has no grad (allow_unused).
 * only_inputs=1 restricts the path to the inputs. */
pd_status  pd_grad(const pd_tensor* tensors, int ntensors,
                   const pd_tensor* inputs, int ninputs,
                   const pd_tensor* grad_tensors, int ngrad_tensors,
                   int retain_graph, int create_graph,
                   int only_inputs, int allow_unused,
                   pd_tensor* out_grads, int nout);

/* Global grad-enabled flag: egr::Controller::Instance().HasGrad() /
 * SetHasGrad (global_utils.h:75/77). Python no_grad/is_grad_enabled go
 * through core._has_grad/_set_has_grad (imperative.cc:641-642). */
int        pd_has_grad(void);
void       pd_set_has_grad(int has_grad);

/* Read/write stop_gradient (autograd meta via eager/utils.h:123/149). */
int        pd_tensor_get_stop_gradient(const pd_tensor t);
pd_status  pd_tensor_set_stop_gradient(pd_tensor t, int stop);

/* Get grad (NULL if none). Caller does NOT own it -- retain() to keep. */
pd_tensor  pd_tensor_grad(const pd_tensor t);

/* Detach: a NEW tensor sharing this storage, cut out of the autograd
 * graph. Mirrors paddle/fluid/pybind/eager_method.cc:1441-1469
 * tensor_method_detach: same impl, same name, fresh autograd meta that
 * copies only Persistable (a fresh meta reports stop_gradient=true,
 * eager/autograd_meta.h:159). Caller owns the returned handle. */
pd_tensor  pd_tensor_detach(const pd_tensor t);

/* Release the accumulated gradient (eager_method.cc:1066 tensor_clear_gradient).
 * set_to_zero!=0 zeroes an initialized dense/selected-rows grad in place and
 * marks the leaf's accumulation node fake-empty (accumulation_node.h:90);
 * set_to_zero==0 releases the grad's memory holder. No grad yet => PD_OK. */
pd_status  pd_tensor_clear_gradient(pd_tensor t, int set_to_zero);

/* Backward gradient hook (egr::TensorHook, paddle/fluid/eager/hooks.h:29;
 * the pybind face is `_register_grad_hook`, eager_method.cc:2239). t must
 * have stop_gradient=false. fn(grad, user_data) receives a NEW pd_tensor
 * over the incoming gradient and OWNS it (transfer-on-create, house rule
 * sec.3.1); it may return a NEW pd_tensor that REPLACES the gradient, or
 * NULL to keep it unchanged (Python's `return None`). The returned id is
 * per grad node (grad_node_info.h:384 next_hook_id_) -- two tensors may
 * carry the same id, so a caller keying a registry on it must also key
 * the tensor shell. Returns the id (>0), or -1 on error. */
typedef pd_tensor (*pd_tensor_hook_fn)(pd_tensor grad, void* user_data);
int64_t    pd_tensor_register_grad_hook(pd_tensor t,
                                        pd_tensor_hook_fn fn,
                                        void* user_data);
/* Remove a previously registered hook by id (unknown id is a no-op). */
pd_status  pd_tensor_remove_grad_hook(pd_tensor t, int64_t hook_id);

/* Retain the gradient of a NON-LEAF tensor (Python Tensor.retain_grads /
 * retain_grad; eager_method.cc:978-993 + hook_utils.cc:55-95). Installs a
 * per-node hook that copies the incoming gradient into the tensor's own
 * grad slot, so t.grad is populated after backward; without it a non-leaf
 * tensor's grad stays nil exactly like Python's None. Leaf tensors always
 * retain (no-op); no-op while autograd is not recording. */
pd_status  pd_tensor_retain_grads(pd_tensor t);

/* ------------------------------------------------------------------ */
/* Group 5: device / stream (6 fns, 01-c-abi.md sec.3.3; impl 2.1.6)  */
/* ------------------------------------------------------------------ */

/* Number of devices of the given kind (pd_place_kind). Error => -1.
 * Source: paddle/phi/backends/device_manager.h:221 GetDeviceCount. */
int        pd_device_count(int kind);

/* Current device index of the given kind, or -1 on error.
 * Source: paddle/phi/backends/gpu/gpu_info.h:58 GetCurrentDeviceId. */
int        pd_device_current(int kind);

/* Make `index` of the given kind the current device. Returns PD_OK.
 * Source: paddle/phi/backends/gpu/gpu_info.h:72 SetDeviceId. */
pd_status  pd_device_set_current(int kind, int index);

/* Block until all work on the given place (kind,index) has finished.
 * Source: paddle/phi/core/device_context.h:184 DeviceContext::Wait(). */
pd_status  pd_device_sync(int kind, int index);

/* Allocated bytes of the kind's memory stats; -1 => unavailable. */
int64_t    pd_device_allocated_bytes(int kind);

/* Pointer to a NUL-terminated device type name for a pd_place_kind
 * (e.g. "CPU", "GPU", "XPU"; "?" if unknown). Never NULL. */
const char* pd_place_kind_name(int kind);

/* One-time eager runtime init (idempotent). MUST be called before any pd_*
 * call that reaches the phi kernel factory (pd_tensor_from_host_buffer,
 * ops). Without it the kernel factory throws. Only the C ABI layer links
 * Paddle (02-binding.md sec.2), so every process embedding paddle_core
 * goes through this -- never static-link Paddle in the embedder itself
 * (duplicate gflags registration, flags_native.cc:309). */
pd_status  pd_init_once(void);

/* ------------------------------------------------------------------ */
/* Group 6: jit layers (6 fns, 08-jit-infer.md sec.3.2; impl 2.1.6)   */
/* ------------------------------------------------------------------ */

/* Opaque handle to a loaded jit::Layer (layer.h:44). */
typedef struct pd_layer_s*  pd_layer;

/* Load a jit-saved program (prefix/dir path). Returns handle or NULL on
 * error (status set). Source: paddle/fluid/jit/serializer.h:78. */
pd_layer   pd_jit_layer_load(const char* path, pd_place place);

/* Release a loaded layer. NULL-safe. */
void       pd_jit_layer_free(pd_layer layer);

/* Forward inputs (tensors array, ntensors count) through the layer.
 * Outputs are written to out array (capacity nout); returns output count.
 * Source: paddle/fluid/jit/layer.h:57. Inputs/outputs borrow; caller owns. */
int        pd_jit_layer_forward(pd_layer layer,
                                const pd_tensor* inputs, int ntensors,
                                pd_tensor* out, int nout);

/* Move the layer to a new place (layer.h:63 to()). Returns PD_OK. */
pd_status  pd_jit_layer_to(pd_layer layer, pd_place place);

/* Function names of the layer (layer.h:73 FunctionNames()).
 * Writes names into buf (capacity nb); returns count. */
int        pd_jit_layer_function_names(pd_layer layer,
                                       char* buf, size_t nbuf, size_t* len);

/* Clone the layer (layer.h:78 Clone() with null stream). */
pd_layer   pd_jit_layer_clone(pd_layer layer);

/* ------------------------------------------------------------------ */
/* Group 7: single-tensor serialization (2 fns, 07-serialization.md)  */
/* ------------------------------------------------------------------ */

/* Save a tensor in Paddle's single-tensor wire format (D19, T-M0-19
 * verified: versioned, lossless, byte-identical re-save).
 * Source: paddle/fluid/framework/io/save_load_tensor.h:20. */
pd_status  pd_tensor_save(const pd_tensor t, const char* path, int overwrite);

/* Load the single-tensor wire format at `path` into a NEW pd_tensor the
 * caller owns (free it). dtype/place come from the file.
 * Source: paddle/fluid/framework/io/save_load_tensor.h:24. */
pd_status  pd_tensor_load(const char* path, pd_tensor* out);

/* ------------------------------------------------------------------ */
/* Group 8: gzip decompression (1 fn, 12-dataset-vision.md sec.4.2)   */
/* ------------------------------------------------------------------ */

/* Decompress a gzip stream in memory. Two-pass protocol (mirrors
 * pd_jit_layer_function_names):
 *   pass 1: out=NULL, cap=0 -> *out_len = required byte count
 *   pass 2: out=buffer, cap>=*out_len -> decompressed bytes written
 * Paddle ships no bindable inflate (grepped paddle/ for gzopen/inflate
 * Init/uncompress: zero hits), so this links zlib (zlib.h:1113-1116
 * inflateInit2 windowBits 15+16 auto-detect gzip). Used by
 * paddle.vision.datasets.MNIST to read the .gz IDX files. */
pd_status  pd_gzip_inflate(const unsigned char* src, size_t src_len,
                           unsigned char* out, size_t cap, size_t* out_len);

/* ------------------------------------------------------------------ */
/* Group 9: image ops (2 fn, 12-dataset-vision.md sec.3.2/4.2)        */
/* ------------------------------------------------------------------ */

/* Resize an image buffer (H,W,C) row-major, mirroring the OpenCV
 * coordinate mapping functional_cv2.py:59-120 delegates to (resize.cpp:
 * nearest floor(dx*scale); bilinear (dx+0.5)*scale-0.5 + 4-neighbour).
 * Insight7 has no 2D resize and Paddle's interp ops are Tensor-level,
 * so transforms (which must stay on insight.Array, 12-dataset-vision.md
 * sec.3.2) call this directly.
 *   interp: 0=nearest, 1=bilinear
 *   dtype:  PD_DTYPE_UINT8 or PD_DTYPE_FLOAT32 only
 * Output size is computable, so one call with dst_cap >=
 * dst_h*dst_w*channels*itemsize suffices; *dst_len gets the count. */
pd_status  pd_image_resize(const unsigned char* src, size_t src_len,
                           int src_h, int src_w, int channels, int dtype,
                           int dst_h, int dst_w, int interpolation,
                           unsigned char* out, size_t dst_cap,
                           size_t* dst_len);

/* ------------------------------------------------------------------ */
/* Group 10: cross-lane tensor registry (3 fns, 13-lanes.md sec.4.1)  */
/* ------------------------------------------------------------------ */

/* Locked process-wide registry holding paddle::Tensor by ID. This is the
 * P13 handle-table fallback: Lanes cannot deep-copy a sol2 usertype
 * (its metatable holds C functions registered under sol2-internal names
 * like `_R/7/place_kind_index`, which Lanes' transfer database does not
 * know; verified 2026-10-28, Q-02 closed). Instead the worker lane puts
 * its batch tensors here, sends only the integer id through the Linda,
 * and the main lane takes them back -- zero data copy (shared_ptr refcount
 * +1), exactly the "只传一个整数" design of 13-lanes.md sec.4.1. */

/* Insert a copy (shared_ptr +1) of the tensor; returns a unique positive
 * id. Thread-safe; ids never reused within a process lifetime. */
int64_t    pd_tensor_registry_put(const pd_tensor t);

/* Remove id from the registry and return a NEW owning shell sharing the
 * same storage (caller frees it). Returns NULL and sets the error slot if
 * the id is absent. */
pd_tensor  pd_tensor_registry_take(int64_t id);

/* Drop every entry (worker teardown: unread tensors are deliberately
 * discarded). No-op on an empty registry. */
void       pd_tensor_registry_clear(void);

/* ------------------------------------------------------------------ */
/* Group 11: GC heap tracking (6 fns, 14-gc.md sec.3.1; layers 1-3)   */
/* ------------------------------------------------------------------ */

/* Torch7-style heap tracking (port of THGeneral.c:134-238, verified
 * against research/_ref/THGeneral.c). Lua's mark-sweep keys off its OWN
 * allocated bytes, so a 64-byte userdata holding a 300MB tensor never
 * triggers GC -- the tensor memory dies only when the shell happens to
 * be swept. Layers 1-3 (account / 1MB batch / x1.4 softmax growth) make
 * Lua GC pressure proportional to the real backing bytes.
 *
 *   pd_gc_account(bytes): bytes>0 = tensor allocated, bytes<0 = freed.
 *     Per-thread `heapDelta` accumulates; when |delta| crosses the
 *     +/-1MB batch (THGeneral.c heapMaxDelta=1e6), the delta is merged
 *     into the global atomic heapSize AND -- ONLY for positive flushes
 *     (THGeneral.c `if (size > 0)`), so a LuaTensor destructor running
 *     inside a Lua GC finalizer can never re-enter lua_gc -- the
 *     thread-local softmax is consulted. When heapSize exceeds
 *     heapSoftmax (init 300MB), the registered handler runs once and,
 *     if the post-GC heap is still > 80% of the softmax, the softmax
 *     grows x1.4 (layers 2-3, THGeneral.c:141-157).
 *
 * Thread-local state (THGeneral.c:134-140): each Lanes lane keeps its
 * own delta + softmax + handler and registers its own lua_State-bound
 * bridge in luaopen_paddle_core; the C ABI never sees a lua_State.
 * Default ON per D6; pd_gc_set_enabled(0) turns it off (14-gc.md 坑④;
 * the Lua surface is paddle.set_heap_tracking). */

/* Account bytes. Handler (if any) may run when a positive flush crosses
 * the softmax. Cheap: two adds + one branch when within the batch. */
void       pd_gc_account(int64_t bytes);

/* Enable/disable tracking for the whole process (default ON, D6).
 * Returns the previous state. Disabling makes later accounts no-ops. */
int        pd_gc_set_enabled(int on);

/* Current tracking state (0/1). Cheap: one atomic load. Lets the sol
 * layer skip byte-computation entirely when tracking is off (the
 * <5% on/off training-speed acceptance, 14-gc.md sec.5). */
int        pd_gc_enabled(void);

/* Adjust the thread-local softmax cap (bytes) at which the handler is
 * triggered. Default 300MB (THGeneral.c:140). Smaller machines may want
 * an earlier -- and therefore cheaper -- collect; the smoke uses 1MB to
 * trigger the handler deterministically. Thread-local, so each lane
 * keeps its own cap (14-gc.md sec.4 坑②). */
void       pd_gc_set_softmax(int64_t bytes);

/* Register the per-thread bridge called when heapSize > heapSoftmax.
 * `data` is passed through untouched (the sol layer binds lua_State*).
 * Thread-local: each lane registers its own in luaopen_paddle_core. */
void       pd_gc_set_handler(void (*handler)(void* data), void* data);

/* Current global tracked heap size (sum of live tensor bytes across all
 * lanes). Diagnostic / smoke surface, never blocks. */
int64_t    pd_gc_tracked_bytes(void);

/* ---- layer 6-8: OOM rescue via RegisterOOMCallback (14-gc.md 3.2) ----
 *
 * Register Paddle's OOM callback (retry_allocator.h:32) so a FAILED
 * allocation triggers a full lua_gc before giving up: the callback runs
 * on the failing thread, invokes that thread's registered bridge (the
 * same one the softmax path uses -- never another lane's lua_State,
 * 14-gc.md 坑②) and returns the RELEASED byte count; Paddle's
 * RetryAllocator retries and only propagates BadAlloc when the callback
 * frees nothing (retry_allocator.cc:60-87).
 *
 * Also forces FLAGS_offload_retry_times > 0: its default is -1, which
 * makes RetryAllocator skip the callback entirely (common/flags.cc:2363,
 * checked at retry_allocator.cc:56).
 *
 * Idempotent; call once from luaopen_paddle_core (module.cc). */
pd_status  pd_gc_register_oom(void);

/* Test hook: invoke the registered OOM callback once, as if an
 * allocation of `fake_bytes` just failed, and return the bytes the
 * callback released (>= 0). Lets the smoke drive the layer 6-8 path
 * deterministically without waiting for a real OOM -- on the CPU-only
 * build, RetryAllocator wraps GPU/XPU allocators only
 * (allocator_facade.cc:403/979/987/1408), so a real BadAlloc here is
 * not routed through the callback. */
int64_t    pd_gc_fire_oom(int64_t fake_bytes);

/* ------------------------------------------------------------------ */
/* Group 12: static-graph trace recorder (P15-A, 15-to-static.md)      */
/* ------------------------------------------------------------------ */

/* Opaque trace-recorder handle (see trace.cc). eager-record: while a
 * trace is active, each generated pd_op_* wrapper ALSO builds the same
 * op into a pir::Program via the typed <Op>Op::Build wrapper (the typed
 * Build owns per-op structure, e.g. scalar attrs become FullOp inputs --
 * pd_op4.cc:4360; a bare Operation::Create would mis-shape the op).
 * pd_trace_run replays the recorded program through run_program_ad_func
 * in inference mode (empty backward_program + is_test, mirroring the
 * Python eval path at partial_program.py:427).
 *
 * One active trace per thread; P15-A traces run on the main lane only.
 * begin -> (feed inputs via pd_trace_input; generated wrappers record)
 *        -> pd_trace_output per fetch -> pd_trace_run -> pd_trace_free. */
typedef struct pd_trace_s* pd_trace;

pd_trace   pd_trace_begin(void);

/* Abandon a trace without running (also safe after pd_trace_run). */
void       pd_trace_free(pd_trace t);

/* Declare `tensor` (a real eager tensor) as a trace input under `name`:
 * emits pd_op.data and makes the tensor a feed for pd_trace_run. The
 * name joins fx_names; run feeds it back under the same name. */
pd_status  pd_trace_input(pd_trace t, pd_tensor tensor, const char* name);

/* Mark `tensor` (a previously-recorded op output) as a fetch under
 * `name`: emits builtin.shadow_output and joins fo_names/fo_values
 * (output lookup by name must match, run_program_impl.cc:225). */
pd_status  pd_trace_output(pd_trace t, pd_tensor tensor, const char* name);

/* Replay the recorded program. Writes up to nout NEW pd_tensor handles
 * the caller owns into outs[]. Returns the produced count, or -1 on
 * error (pd_last_error). */
int        pd_trace_run(pd_trace t, pd_tensor* outs, int nout);

/* pd_trace_run with NEW tensors for the DECLARED inputs (pd_trace_input
 * order): xs[i] replaces declared input i, auto-declared feeds (weights
 * met during the trace) keep their captured tensors. xs==NULL behaves
 * exactly like pd_trace_run (replays the captured inputs); otherwise nx
 * must equal the number of pd_trace_input calls. */
int        pd_trace_run2(pd_trace t, const pd_tensor* xs, int nx,
                         pd_tensor* outs, int nout);

/* 1 while a trace is active on this thread, else 0. The sol layer gates
 * Tensor:item() on it (15-to-static.md sec.4 pit 3: reading a value
 * during trace silently freezes the control-flow branch). The C ABI
 * needs its own name -- trace_ctx.h's pd_trace_active is C++-internal. */
int        pd_trace_is_active(void);

/* End the RECORDING phase (all pd_trace_output done): the thread's
 * active-trace slot is cleared so later eager ops stop recording, but
 * the program/handle stay alive for pd_trace_run2. The recorder itself
 * is released by pd_trace_free. */
void       pd_trace_end(pd_trace t);

/* Save the recorded program + weight tensors in the PIR inference format
 * Python paddle.jit.load reads (M3 gate): <path_prefix>.json via
 * pir::WriteModule(trainable=true, so the persistable opresult attr
 * survives; interface.h:40) + <path_prefix>.pdiparams via
 * pir::SaveCombineFunction (interface.h:107). Transform runs on a CLONE
 * (program.h:58) so the trace stays runnable after save:
 *   - weight feeds (pd_op.data discovered during trace) -> builtin.parameter
 *     with persistable=true: the load path collects params via
 *     get_pir_parameters (builtin.parameter branch, pir_io.py:62) and
 *     only loads those -- _load_pir_parameter_vars filters
 *     var.persistable (pir_translated_layer.py:199)
 *   - builtin.shadow_output -> pd_op.fetch: the load path REMOVES fetch
 *     ops and re-adds shadow_output via set_persistable_value
 *     (pir_translated_layer.py:121-128); a bare shadow_output is never
 *     recognized as an output (output_vars would stay empty)
 * Declared inputs stay pd_op.data: they become the user feeds
 * (_PirProgramHolder._preprocess collects pd_op.data results,
 * pir_translated_layer.py:106). The .pdiparams entry order is sorted by
 * name, mirroring save_vars_pir (pir_io.py:411-424). */
pd_status  pd_trace_save(pd_trace t, const char* path_prefix);

/* ------------------------------------------------------------------ */
/* Group 13: custom op loading (P16, 16-cpp-extension.md)             */
/* ------------------------------------------------------------------ */
/* Load a user-compiled custom-operator DLL (PD_BUILD_OP, op_meta_info.h:
 * 1164) and register every op into BOTH the PIR dialect (custom_op. prefix,
 * custom_operator.cc:1285 -> CustomOpDialect::RegisterCustomOp, so the
 * op participates in pir program assembly + PdOpLowerToKernelPass's
 * HandleForCustomOp) and the legacy fluid OpInfo table (so kernels are
 * reachable; custom_operator.cc:1279-1315). dso_path must be ABSOLUTE
 * (phi::dynload::GetOpDsoHandle resolves against the loader's search
 * path, relative names are a footgun).
 *
 * names receives the registered op names (one NUL-terminated string each,
 * no custom_op. prefix), written consecutively; cap is the buffer size in
 * bytes. Returns the TOTAL number of op names (regardless of cap); on
 * error returns -1 with pd_last_error set. Pedantic callers use the
 * returned count with a big-enough buffer; if count > cap the names are
 * truncated but the op registration is already complete.
 */
int pd_load_op_meta_info(const char* dso_path, char* names, int cap);

/* ------------------------------------------------------------------ */
/* Group 14: custom op EXECUTION (P16, 16-cpp-extension.md)           */
/* ------------------------------------------------------------------ */

/* Attribute value kinds a custom op can carry (op_meta_info.h attrs_).
 * Values map 1:1 to the Paddle attribute type strings in
 * static_api_run_custom_op (manual_static_op_function.h:672-810):
 *   bool / int / float / double / int64_t / std::string /
 *   std::vector<int> / std::vector<float> / std::vector<int64_t> /
 *   std::vector<std::string>. */
typedef enum {
  PD_ATTR_BOOL = 0,      /* value -> const int*    (0/1)               */
  PD_ATTR_INT,           /* value -> const int*                        */
  PD_ATTR_FLOAT,         /* value -> const float*                      */
  PD_ATTR_DOUBLE,        /* value -> const double*                     */
  PD_ATTR_INT64,         /* value -> const int64_t*                    */
  PD_ATTR_STRING,        /* value -> const char**  (C string)          */
  PD_ATTR_VEC_INT,       /* value -> const int*    (len elements)      */
  PD_ATTR_VEC_FLOAT,     /* value -> const float*  (len elements)      */
  PD_ATTR_VEC_INT64,     /* value -> const int64_t*(len elements)      */
  PD_ATTR_VEC_STRING     /* value -> const char**  (len C strings)     */
} pd_attr_type;

/* Run a loaded custom op (registered by pd_load_op_meta_info) in PIR
 * inference mode and return its outputs. No struct in the ABI (01-c-abi
 * sec.4 坑④): inputs and attrs are parallel arrays, attrs follow the
 * op's attrs_ declaration ORDER (manual_static_op_function.h:672-810).
 *
 *   op_type:  op name WITHOUT the custom_op. prefix ("custom_relu")
 *   inputs:   ninputs pd_tensor handles, one per non-vector input in the
 *             op's inputs_ declaration order (duplicable / vector inputs
 *             are NOT supported yet -- error).
 *   attrs:    one entry per op attr, in declaration order. attr_types[i]
 *             is the pd_attr_type; attr_values[i] points to the typed
 *             value (see the enum comment); attr_lens[i] is the element
 *             count (1 for scalars/strings, N for vectors). attrs may be
 *             NULL when the op has no attrs (nattrs == 0).
 *   outs:     receives nout NEW pd_tensor handles the caller owns (free
 *             each). Returns the produced count (== outs of the op); -1
 *             on error with pd_last_error set.
 *
 * Execution blueprint (static_api_run_custom_op,
 * manual_static_op_function.h:561-966):
 *   OpMetaInfoMap lookup -> inputs/attrs/outputs/inplace_map
 *   -> pir_op_name = "custom_op." + op_type (+ "_" if inplace)
 *   -> OpInfo lookup -> OperationArgument -> input feeds (pd_op.data)
 *   -> attrs as pir attributes -> RunInferShape/RunInferDtype
 *   -> output DenseTensorType -> Build -> shadow_output per fetch
 *   -> run_program_ad_func (inference: empty backward + is_test).
 */
int pd_custom_op_run(const char* op_type,
                     const pd_tensor* inputs, int ninputs,
                     const int* attr_types, const void* const* attr_values,
                     const int* attr_lens, int nattrs,
                     pd_tensor* outs, int nout);

/* Query a loaded custom op's schema (inputs / outputs / attrs names, in
 * declaration order). Serialized into `buf` as three newline-terminated
 * lines of comma-joined names; the attrs line carries "name:type" entries
 * (ParseAttrStr's second field). Returns the byte count (cap <= 0 or
 * buf == NULL asks for the size only) or -1 with pd_last_error set. The
 * Lua cpp_extension face uses this to build argument-aware callables
 * (16-cpp-extension.md sec 3.2 step 5): how many positional tensors the
 * op reads and which named attrs it accepts. */
int pd_custom_op_meta(const char* op_type, char* buf, int cap);

/* Run a loaded custom op in EAGER mode (autograd-tracked) and return its
 * outputs. Unlike pd_custom_op_run (PIR inference, no graph), this path
 * mirrors eager_api_run_custom_op (eager_functions.cc:552-930): it fills
 * a CustomOpKernelContext, runs the user kernel via egr::run_custom_op_impl
 * (custom_operator_utils.cc:786) WITHOUT any static-graph program, and --
 * when any input requires grad and a grad op is registered (vec_map.size()
 * > 1) -- creates an egr::RunCustomOpNode (custom_operator_node.h) and
 * hooks it to the outputs via EagerUtils::SetHistory, so a later
 * pd_backward/pd_grad can run the user's PD_BUILD_GRAD_OP kernel.
 *
 * The node's slot map (grad_outputs/grad_inputs <-> fwd inputs/outputs)
 * is built here from OpMetaInfo maps exactly like the pybind forward-BF
 * ConstructFwdAndBwdMap (eager_functions.cc:367-443); the double-grad
 * builder (custom_operator_node.cc:28) remains out of scope on the C
 * ABI until a double-grad op shows up in a smoke.
 *
 * Same attrs layout as pd_custom_op_run (paddle_c.h Group 14). Returns
 * the number of produced outputs, or -1 with pd_last_error set. */
int pd_custom_op_eager_run(const char* op_type,
                           const pd_tensor* inputs, int ninputs,
                           const int* attr_types, const void* const* attr_values,
                           const int* attr_lens, int nattrs,
                           pd_tensor* outs, int nout);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif  /* PADDLE_C_H */
