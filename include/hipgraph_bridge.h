/**
 * @file hipgraph_bridge.h
 * @brief gfxGRAPH — CUDA Graph → HIP Graph translation layer for gfx1030
 *
 * Bridges 4 CUDA Graph parity gaps on AMD RDNA2:
 *   Gap 51: Conditional execution (per-branch exec dispatch)
 *   Gap 52: Rapid graph launch pipeline (Upload + event-tracked double-buffer)
 *   Gap 53: Dynamic input shapes (bucketing + param update)
 *   Gap 54: Capture composition (sequential + child graph nodes)
 */

#pragma once
#include <hip/hip_runtime.h>
#include <pthread.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#  if defined(HGB_BUILD_SHARED)
#    define HGB_EXPORT __declspec(dllexport)
#  else
#    define HGB_EXPORT __declspec(dllimport)
#  endif
#else
#  define HGB_EXPORT __attribute__((visibility("default")))
#endif

/* ── Version & Lifecycle ────────────────────────────── */

#define HGB_VERSION_MAJOR 0
#define HGB_VERSION_MINOR 3
#define HGB_VERSION_PATCH 4

#define HGB_MAX_BRANCHES 32
#define HGB_MAX_BUCKETS  64

typedef struct {
    int major;
    int minor;
    int patch;
    const char* gfx_target;
    const char* rocm_version; /* Legacy ABI name: HIP runtime version string. */
} hgb_version_t;

HGB_EXPORT hgb_version_t hgb_get_version(void);

/**
 * Initialize the bridge. Call once before any other hgb_* function.
 * Validates gfx1030 target and caches device properties.
 */
HGB_EXPORT hipError_t hgb_init(void);

/** Release all cached resources. Safe to call multiple times. */
HGB_EXPORT void hgb_shutdown(void);

/** Check if bridge is initialized. Returns 1 if init'd, 0 otherwise. */
HGB_EXPORT int hgb_is_initialized(void);

/* ── Gap 51: Conditional Execution ──────────────────── */

typedef struct {
    hipGraphExec_t*   branch_execs;
    int               num_branches;
    int               device_id;
    pthread_mutex_t   lock;
} hgb_conditional_t;

/**
 * Create a conditional graph with per-branch exec dispatch.
 * Each branch graph is instantiated independently; launch selects one.
 *
 * @param graphs   Array of sub-graphs, one per branch
 * @param count    Number of branches (1..HGB_MAX_BRANCHES, typically 2 for if/else)
 * @param out      Populated conditional handle
 * @return hipSuccess or error code
 */
HGB_EXPORT hipError_t hgb_conditional_create(
    hipGraph_t*         graphs,
    int                 count,
    hgb_conditional_t*  out
);

/**
 * Select a branch by index and launch on the given stream.
 */
HGB_EXPORT hipError_t hgb_conditional_launch(
    hgb_conditional_t*  cond,
    int                 branch_index,
    hipStream_t         stream
);

/**
 * Select branch from device-side flag (requires host sync).
 * Reads *d_flag, uses as branch index.
 */
HGB_EXPORT hipError_t hgb_conditional_launch_by_flag(
    hgb_conditional_t*  cond,
    int*                d_flag,
    hipStream_t         stream
);

HGB_EXPORT void hgb_conditional_destroy(hgb_conditional_t* cond);

/* ── Gap 52: Rapid Graph Launch Pipeline ────────────── */

typedef enum {
    HGB_EXEC_IDLE      = 0,
    HGB_EXEC_UPLOADED   = 1,
    HGB_EXEC_IN_FLIGHT  = 2,
} hgb_exec_state_t;

typedef struct {
    hipGraphExec_t    exec[2];
    hipStream_t       stream;
    hipEvent_t        event;
    hgb_exec_state_t  state[2];
    int               active;
    int               launched;
    int               device_id;
    pthread_mutex_t   lock;
} hgb_pipeline_t;

/**
 * Create a double-buffered graph launch pipeline.
 * Pre-uploads graph to GPU for ~44μs launch latency.
 */
HGB_EXPORT hipError_t hgb_pipeline_create(
    hipGraph_t       graph,
    hgb_pipeline_t*  out
);

/** Launch active graph and swap buffers. */
HGB_EXPORT hipError_t hgb_pipeline_launch(hgb_pipeline_t* pipe);

/** Update kernel params on inactive buffer (live on next launch). */
HGB_EXPORT hipError_t hgb_pipeline_update_kernel(
    hgb_pipeline_t*       pipe,
    hipGraphNode_t        node,
    hipKernelNodeParams*  params
);

HGB_EXPORT void hgb_pipeline_destroy(hgb_pipeline_t* pipe);

HGB_EXPORT hipError_t hgb_pipeline_update_and_launch(
    hgb_pipeline_t*       pipe,
    hipGraphNode_t        node,
    hipKernelNodeParams*  params
);

/* ── Native Telemetry ───────────────────────────────── */

#define HGB_PROFILER_CAPACITY 4096

typedef enum {
    HGB_PROFILE_EVENT_UNKNOWN             = 0,
    HGB_PROFILE_EVENT_PIPELINE_CREATE     = 1,
    HGB_PROFILE_EVENT_PIPELINE_UPLOAD     = 2,
    HGB_PROFILE_EVENT_PIPELINE_LAUNCH     = 3,
    HGB_PROFILE_EVENT_PIPELINE_UPDATE     = 4,
    HGB_PROFILE_EVENT_COMPOSE_LAUNCH      = 5,
    HGB_PROFILE_EVENT_SHAPE_LAUNCH        = 6,
    HGB_PROFILE_EVENT_DEVICE_CLOCK_PROBE  = 7,
} hgb_profile_event_kind_t;

typedef struct {
    uint64_t seq;
    uint64_t timestamp_ns;
    uint64_t duration_ns;
    uint64_t value0;
    uint64_t value1;
    uint32_t event;
    uint32_t device_id;
    uint32_t stream_id;
    uint32_t flags;
} hgb_profile_sample_t;

typedef struct {
    uint64_t written;
    uint64_t dropped;
    uint64_t capacity;
} hgb_profile_counters_t;

/** Monotonic host timestamp in nanoseconds, suitable for native reports. */
HGB_EXPORT uint64_t hgb_monotonic_ns(void);

/** Reset the native cyclic profiler buffer. Safe while no producer is active. */
HGB_EXPORT void hgb_profiler_reset(void);

/** Record one native event into the lock-free cyclic profiler buffer. */
HGB_EXPORT uint64_t hgb_profiler_record(
    uint32_t event,
    uint64_t duration_ns,
    uint64_t value0,
    uint64_t value1
);

/**
 * Copy the newest profiler samples into caller memory.
 *
 * Returns the number of samples copied. Samples are ordered oldest to newest.
 */
HGB_EXPORT size_t hgb_profiler_snapshot(
    hgb_profile_sample_t*   out,
    size_t                  max_samples,
    hgb_profile_counters_t* counters
);

/* ── Gap 53: Dynamic Shape Management ───────────────── */

typedef hipError_t (*hgb_capture_fn)(int size, hipGraph_t* out, void* ctx);

typedef struct {
    int*             bucket_sizes;
    int              num_buckets;
    hipGraphExec_t*  execs;
    hipGraph_t*      graphs;
    void**           static_bufs;
    hipEvent_t*      events;       /**< Per-bucket event for in-flight tracking */
    int              device_id;
    pthread_mutex_t  lock;
} hgb_shape_pool_t;

/**
 * Create a shape-bucketed graph pool.
 *
 * @param graph_fn    Callback that captures a graph for a given size
 * @param ctx         User context passed to graph_fn
 * @param buckets     Sorted array of bucket sizes
 * @param num_buckets Length of buckets array
 * @param out         Populated shape pool
 */
HGB_EXPORT hipError_t hgb_shape_pool_create(
    hgb_capture_fn    graph_fn,
    void*             ctx,
    const int*        buckets,
    int               num_buckets,
    hgb_shape_pool_t* out
);

/**
 * Launch graph for the given input size.
 * Selects smallest bucket >= size. Returns actual bucket used.
 */
HGB_EXPORT hipError_t hgb_shape_pool_launch(
    hgb_shape_pool_t* pool,
    int               input_size,
    hipStream_t       stream,
    int*              actual_bucket
);

/** Update kernel params in-place for a specific bucket (no re-instantiate). */
HGB_EXPORT hipError_t hgb_shape_pool_update_params(
    hgb_shape_pool_t*     pool,
    int                   bucket_index,
    hipGraphNode_t        node,
    hipKernelNodeParams*  params
);

HGB_EXPORT void hgb_shape_pool_destroy(hgb_shape_pool_t* pool);

/* ── Capture-safe paged decode ──────────────────────────
 *
 * Fixes decode-attention-under-hipGraph replay-data-unsafety: a captured decode graph that bakes the
 * per-step sequence length / block table BY VALUE garbles when replayed as the sequence grows (each
 * replay attends the capture-time length). This pool owns PERSISTENT device metadata buffers at fixed
 * addresses; the captured graph reads them, and replay = memcpy(live -> persistent) + hipGraphLaunch.
 * No hipGraphExec*SetParams — the kernel-node pointer args never change, only the buffer CONTENTS, so
 * the captured node reads fresh data. One graph per bucket (bucket-constant max) replays correctly for
 * every decode step. (Wires the previously-vestigial hgb_shape_pool_t::static_bufs slot, the right way.)
 */

/**
 * Capture callback for decode. Build a graph for `bucket_max` whose decode kernel reads the supplied
 * PERSISTENT device metadata buffers — d_seq_lens[max_num_seqs] and
 * d_block_tables[max_num_seqs * max_blocks_per_seq]. The SAME buffers are passed for every bucket, so a
 * single in-place refresh before launch updates whichever bucket's graph runs. Sizing args (head/page
 * geometry, kernel pointers) ride in `ctx`.
 */
typedef hipError_t (*hgb_decode_capture_fn)(
    int         bucket_max,
    const int*  d_seq_lens,
    const int*  d_block_tables,
    hipGraph_t* out,
    void*       ctx
);

typedef struct {
    int*             bucket_sizes;
    int              num_buckets;
    hipGraphExec_t*  execs;
    hipGraph_t*      graphs;
    hipEvent_t*      events;            /**< Per-bucket event for in-flight tracking */
    int*             d_seq_lens;        /**< persistent device int[max_num_seqs] */
    int*             d_block_tables;    /**< persistent device int[max_num_seqs*max_blocks_per_seq] */
    int              max_num_seqs;
    int              max_blocks_per_seq;
    int              device_id;
    pthread_mutex_t  lock;
} hgb_decode_pool_t;

/**
 * Create a capture-safe decode pool: allocate the persistent metadata buffers, then capture one graph
 * per bucket via `fn` (each reading those buffers) and instantiate it. `buckets` = ascending per-bucket
 * max sequence lengths.
 */
HGB_EXPORT hipError_t hgb_decode_pool_create(
    hgb_decode_capture_fn fn,
    void*                 ctx,
    const int*            buckets,
    int                   num_buckets,
    int                   max_num_seqs,
    int                   max_blocks_per_seq,
    hgb_decode_pool_t*    out
);

/**
 * Refresh the persistent metadata in place from host arrays, then launch the smallest bucket >=
 * input_size. `h_seq_lens` is int[num_seqs]; `h_block_tables` is int[num_seqs*max_blocks_per_seq]
 * (may be NULL to skip the block-table copy). The memcpy is enqueued on `stream` before the launch, so
 * the replay sees the fresh metadata. Returns the actual bucket used in `actual_bucket`.
 */
HGB_EXPORT hipError_t hgb_decode_pool_replay(
    hgb_decode_pool_t* pool,
    int                input_size,
    const int*         h_seq_lens,
    int                num_seqs,
    const int*         h_block_tables,
    hipStream_t        stream,
    int*               actual_bucket
);

HGB_EXPORT void hgb_decode_pool_destroy(hgb_decode_pool_t* pool);

/* ── Gap 54: Capture Compositor ─────────────────────── */

typedef struct {
    hipGraph_t      composed;
    hipGraphExec_t  exec;
    hipGraphNode_t* child_nodes;
    int             num_children;
    hipStream_t     last_stream;  /**< Last stream used for launch (for sync-before-update) */
    hipEvent_t      last_event;   /**< Event recorded on the last launch when tracking is available */
    int             device_id;
    pthread_mutex_t lock;
} hgb_composed_graph_t;

/**
 * Compose multiple sub-graphs into one via child graph nodes.
 *
 * @param sub_graphs  Array of pre-captured sub-graphs
 * @param count       Number of sub-graphs
 * @param deps        Dependency array: deps[i] = parent index, -1 = root
 * @param out         Populated composed graph
 */
HGB_EXPORT hipError_t hgb_compose_graphs(
    hipGraph_t*           sub_graphs,
    int                   count,
    const int*            deps,
    hgb_composed_graph_t* out
);

/** Update a child sub-graph without re-instantiation. */
HGB_EXPORT hipError_t hgb_compose_update_child(
    hgb_composed_graph_t* comp,
    int                   child_index,
    hipGraph_t            new_sub_graph
);

HGB_EXPORT hipError_t hgb_compose_launch(
    hgb_composed_graph_t* comp,
    hipStream_t           stream
);

HGB_EXPORT void hgb_compose_destroy(hgb_composed_graph_t* comp);

/* ── Opaque Native Runtime Handles ──────────────────── */

typedef struct hgb_pipeline_handle hgb_pipeline_handle_t;
typedef struct hgb_composed_graph_handle hgb_composed_graph_handle_t;
typedef struct hgb_decode_pool_handle hgb_decode_pool_handle_t;

/**
 * Create an opaque double-buffered pipeline handle for FFI callers.
 *
 * This keeps pthread/HIP struct layout out of the Rust ABI while preserving
 * the native launch path.
 */
HGB_EXPORT hipError_t hgb_pipeline_handle_create(
    hipGraph_t              graph,
    hgb_pipeline_handle_t** out
);

HGB_EXPORT hipError_t hgb_pipeline_handle_launch(hgb_pipeline_handle_t* handle);

HGB_EXPORT hipError_t hgb_pipeline_handle_update_kernel(
    hgb_pipeline_handle_t*  handle,
    hipGraphNode_t          node,
    hipKernelNodeParams*    params
);

HGB_EXPORT hipError_t hgb_pipeline_handle_update_and_launch(
    hgb_pipeline_handle_t*  handle,
    hipGraphNode_t          node,
    hipKernelNodeParams*    params
);

HGB_EXPORT void hgb_pipeline_handle_destroy(hgb_pipeline_handle_t* handle);

HGB_EXPORT hipError_t hgb_composed_handle_create(
    hipGraph_t*                  sub_graphs,
    int                          count,
    const int*                   deps,
    hgb_composed_graph_handle_t** out
);

HGB_EXPORT hipError_t hgb_composed_handle_launch(
    hgb_composed_graph_handle_t* handle,
    hipStream_t                  stream
);

HGB_EXPORT hipError_t hgb_composed_handle_update_child(
    hgb_composed_graph_handle_t* handle,
    int                          child_index,
    hipGraph_t                   new_sub_graph
);

HGB_EXPORT void hgb_composed_handle_destroy(hgb_composed_graph_handle_t* handle);

/* Capture-safe decode pool (opaque handle over hgb_decode_pool_*). */
HGB_EXPORT hipError_t hgb_decode_pool_handle_create(
    hgb_decode_capture_fn      fn,
    void*                      ctx,
    const int*                 buckets,
    int                        num_buckets,
    int                        max_num_seqs,
    int                        max_blocks_per_seq,
    hgb_decode_pool_handle_t** out
);

HGB_EXPORT hipError_t hgb_decode_pool_handle_replay(
    hgb_decode_pool_handle_t* handle,
    int                       input_size,
    const int*                h_seq_lens,
    int                       num_seqs,
    const int*                h_block_tables,
    hipStream_t               stream,
    int*                      actual_bucket
);

HGB_EXPORT void hgb_decode_pool_handle_destroy(hgb_decode_pool_handle_t* handle);

/* ── Utilities ──────────────────────────────────────── */

/** Check if running on gfx1030. Returns hipSuccess or hipErrorInvalidDevice. */
HGB_EXPORT hipError_t hgb_validate_gfx1030(void);

/** Enable debug logging (also via env HGB_DEBUG=1). */
HGB_EXPORT void hgb_set_debug(int enabled);

#ifdef __cplusplus
}
#endif
