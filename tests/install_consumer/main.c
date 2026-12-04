#include <math.h>
#include <stdio.h>
#include <string.h>

#include "xtbloom/xtbloom.h"

/* Minimal DLPack 1.0 layout mirror used only to consume the managed tensor
 * exported by the installed-library ABI.  The native producer owns this
 * object until the importing consumer invokes its deleter. */
typedef struct consumer_dl_tensor {
  void* data;
  struct {
    int32_t device_type;
    int32_t device_id;
  } device;
  int32_t ndim;
  struct {
    uint8_t code;
    uint8_t bits;
    uint16_t lanes;
  } dtype;
  int64_t* shape;
  int64_t* strides;
  uint64_t byte_offset;
} consumer_dl_tensor_t;

typedef struct consumer_dl_managed_tensor_versioned consumer_dl_managed_tensor_versioned_t;
typedef void (*consumer_dlpack_deleter_t)(consumer_dl_managed_tensor_versioned_t*);
struct consumer_dl_managed_tensor_versioned {
  uint32_t version_major;
  uint32_t version_minor;
  void* manager_ctx;
  consumer_dlpack_deleter_t deleter;
  uint64_t flags;
  consumer_dl_tensor_t dl_tensor;
};

_Static_assert(sizeof(consumer_dl_tensor_t) == 48,
               "installed DLPack tensor mirror must remain 48 bytes");
_Static_assert(sizeof(consumer_dl_managed_tensor_versioned_t) == 80,
               "installed DLPack managed-tensor mirror must remain 80 bytes");
_Static_assert(XTBLOOM_RESULT_OWNER_OPTIONS_V1_SIZE <= sizeof(xtbloom_result_owner_options_t),
               "result-owner options prefix must fit the public layout");
_Static_assert(XTBLOOM_DLPACK_VIEW_V1_SIZE == sizeof(xtbloom_dlpack_view_t),
               "DLPack view v1 prefix must cover the complete public layout");

_Static_assert(XTBLOOM_COMPUTE_OPTIONS_V1_SIZE == 48,
               "installed ABI-v1 compute-options prefix must remain 48 bytes");
_Static_assert(XTBLOOM_COMPUTE_OPTIONS_V2_SIZE == 56,
               "installed ABI-v2 compute-options prefix must remain 56 bytes");
_Static_assert(XTBLOOM_COMPUTE_OPTIONS_V3_SIZE == 80,
               "installed ABI-v3 compute-options image must remain 80 bytes");
_Static_assert(offsetof(xtbloom_compute_options_t, scc_start_mode) == 48,
               "installed ABI-v2 start mode offset must remain stable");
_Static_assert(offsetof(xtbloom_compute_options_t, scc_mixer) == 56,
               "installed ABI-v3 mixer offset must remain stable");
_Static_assert(offsetof(xtbloom_compute_options_t, scc_mixer_history) == 60,
               "installed ABI-v3 mixer-history offset must remain stable");
_Static_assert(offsetof(xtbloom_compute_options_t, scc_mixer_damping) == 64,
               "installed ABI-v3 mixer-damping offset must remain stable");
_Static_assert(offsetof(xtbloom_compute_options_t, determinism) == 72,
               "installed ABI-v3 determinism offset must remain stable");
_Static_assert(sizeof(xtbloom_compute_options_t) == XTBLOOM_COMPUTE_OPTIONS_V3_SIZE,
               "installed compute-options layout must include the ABI-v3 suffix");

_Static_assert(XTBLOOM_BATCH_V1_SIZE == 328, "installed ABI-v1 batch prefix must remain 328 bytes");
_Static_assert(XTBLOOM_BATCH_V2_SIZE == 352, "installed ABI-v2 batch prefix must remain 352 bytes");
_Static_assert(XTBLOOM_BATCH_V3_SIZE == 408, "installed ABI-v3 batch image must remain 408 bytes");
_Static_assert(XTBLOOM_BATCH_V4_SIZE == 456, "installed ABI-v4 batch image must be 456 bytes");
_Static_assert(offsetof(xtbloom_batch_t, cell_matrices) == 408,
               "installed ABI-v4 cell matrices must follow ABI v3");
_Static_assert(offsetof(xtbloom_batch_t, periodic_axes) == 432,
               "installed ABI-v4 periodic axes must follow cell matrices");
_Static_assert(sizeof(xtbloom_batch_t) == XTBLOOM_BATCH_V4_SIZE,
               "installed batch layout must include the ABI-v4 lattice suffix");
_Static_assert(sizeof(xtbloom_periodic_axes_t) == sizeof(int32_t),
               "installed periodic-axis mask must remain fixed-width");
_Static_assert(XTBLOOM_BATCH_RESULT_V1_SIZE == 184,
               "installed ABI-v1 batch-result prefix must remain 184 bytes");
_Static_assert(XTBLOOM_BATCH_RESULT_V2_SIZE == 280,
               "installed ABI-v2 batch-result image must remain 280 bytes");
_Static_assert(XTBLOOM_BATCH_RESULT_V3_SIZE == 304,
               "installed ABI-v3 batch-result image must remain 304 bytes");
_Static_assert(sizeof(xtbloom_batch_result_t) == XTBLOOM_BATCH_RESULT_V3_SIZE,
               "installed batch-result layout must include the ABI-v3 suffix");
_Static_assert(sizeof(xtbloom_interaction_t) == XTBLOOM_INTERACTION_V1_SIZE,
               "installed interaction descriptor image must remain 32 bytes");
_Static_assert(offsetof(xtbloom_batch_t, interaction_descriptors) == 360,
               "installed interaction descriptor outlet offset must remain stable");
_Static_assert(offsetof(xtbloom_interaction_t, payload_offset) == 16,
               "installed interaction payload offset must remain stable");
_Static_assert(offsetof(xtbloom_batch_result_t, spin_populations) == 256,
               "installed reserved result outlet offsets must remain stable");
_Static_assert(offsetof(xtbloom_batch_result_t, strain_derivatives) == 280,
               "installed strain result outlet offset must remain stable");
_Static_assert(XTBLOOM_RESULT_DIPOLE_MOMENTS == (1 << 4),
               "installed dipole publication result flag must remain at bit 4");
_Static_assert(sizeof(xtbloom_request_state_t) == sizeof(int32_t),
               "installed request state tag must remain 32-bit");
_Static_assert(XTBLOOM_REQUEST_INFO_V1_SIZE == 24,
               "installed request-info ABI-v1 image must remain 24 bytes");
_Static_assert(sizeof(xtbloom_request_info_t) == XTBLOOM_REQUEST_INFO_V1_SIZE,
               "installed request-info layout must end at ABI v1");
_Static_assert(offsetof(xtbloom_request_info_t, completion_status) == 12,
               "installed request completion status offset must remain stable");
_Static_assert(XTBLOOM_GFN2_SCC_STATE_INFO_V1_SIZE == 80,
               "installed GFN2 SCC state-info ABI-v1 image must remain 80 bytes");
_Static_assert(XTBLOOM_GFN2_SCC_STATE_VIEW_V1_SIZE == 224,
               "installed GFN2 SCC state-view ABI-v1 image must remain 224 bytes");
_Static_assert(XTBLOOM_GFN2_SCC_STATE_EXPORT_V1_SIZE == 224,
               "installed GFN2 SCC state-export ABI-v1 image must remain 224 bytes");
_Static_assert(XTBLOOM_GFN2_SCC_OBSERVATION_V1_SIZE == 184,
               "installed GFN2 SCC observation ABI-v1 image must remain 184 bytes");

/* Prove that an external C consumer can own and inspect the additive request
 * ABI without any CUDA headers. CPU enqueue is an explicit capability probe:
 * it returns NOT_SUPPORTED before touching descriptors or request state. */
static int run_installed_request_shell(xtbloom_context_t* context) {
  xtbloom_request_info_t info;
  if (xtbloom_request_info_init(&info, sizeof(info)) != XTBLOOM_STATUS_SUCCESS) {
    return 30;
  }
  xtbloom_request_t* request = NULL;
  if (xtbloom_request_create(context, &request) != XTBLOOM_STATUS_SUCCESS || request == NULL) {
    return 31;
  }
  if (xtbloom_request_query(request, &info) != XTBLOOM_STATUS_SUCCESS ||
      info.state != XTBLOOM_REQUEST_IDLE || info.completion_status != XTBLOOM_STATUS_SUCCESS ||
      info.result_flags != 0u || strcmp(xtbloom_request_get_error(request), "") != 0) {
    xtbloom_request_destroy(request);
    return 32;
  }
  if (xtbloom_context_get_backend(context) == XTBLOOM_BACKEND_CPU &&
      xtbloom_compute_enqueue(context, NULL, NULL, NULL, request) != XTBLOOM_STATUS_NOT_SUPPORTED) {
    xtbloom_request_destroy(request);
    return 33;
  }
  if (xtbloom_request_wait(request, &info) != XTBLOOM_STATUS_SUCCESS ||
      info.state != XTBLOOM_REQUEST_IDLE) {
    xtbloom_request_destroy(request);
    return 34;
  }
  xtbloom_request_destroy(request);
  return 0;
}

typedef enum consumer_mode {
  CONSUMER_MODE_SMOKE,
  CONSUMER_MODE_CPU,
  CONSUMER_MODE_CUDA
} consumer_mode_t;

/* Exercise the installed xtbloom-owned result arena and DLPack export ABI on a
 * host arena (works on every backend without a CUDA compiler in this
 * consumer, and proves the additive #214 symbols are exported and usable). */
static const int64_t result_shape[] = {4};
static int run_installed_result_owner(void) {
  xtbloom_result_owner_options_t options;
  if (xtbloom_result_owner_options_init(&options, sizeof(options)) != XTBLOOM_STATUS_SUCCESS) {
    fprintf(stderr, "installed result-owner options init failed: %s\n", xtbloom_get_last_error());
    return 20;
  }
  options.memory_space = XTBLOOM_MEMORY_HOST;
  options.device_id = -1;
  options.size_bytes = 128;

  xtbloom_result_owner_t* owner = NULL;
  if (xtbloom_result_owner_create(&options, &owner) != XTBLOOM_STATUS_SUCCESS || owner == NULL) {
    fprintf(stderr, "installed result-owner create failed: %s\n", xtbloom_get_last_error());
    return 21;
  }

  xtbloom_buffer_t arena;
  if (xtbloom_result_owner_buffer(owner, &arena) != XTBLOOM_STATUS_SUCCESS || arena.data == NULL ||
      arena.size_bytes != 128u || arena.memory_space != XTBLOOM_MEMORY_HOST) {
    fprintf(stderr, "installed result-owner buffer view is inconsistent\n");
    xtbloom_result_owner_release(owner);
    return 22;
  }

  xtbloom_dlpack_view_t view;
  memset(&view, 0, sizeof(view));
  view.struct_size = sizeof(view);
  view.api_version = XTBLOOM_API_VERSION;
  view.byte_offset = 0;
  view.dtype_code = 2;
  view.dtype_bits = 64;
  view.dtype_lanes = 1;
  view.ndim = 1;
  view.shape = result_shape;
  void* managed = NULL;
  if (xtbloom_result_owner_export_dltensor(owner, &view, 1, &managed) != XTBLOOM_STATUS_SUCCESS ||
      managed == NULL) {
    fprintf(stderr, "installed result-owner DLPack export failed: %s\n", xtbloom_get_last_error());
    xtbloom_result_owner_release(owner);
    return 23;
  }

  /* Release the producer reference, then consume the single-use DLPack
   * transfer.  The managed-tensor deleter drops the export reference and
   * frees both the copied descriptor and the arena exactly once. */
  xtbloom_result_owner_release(owner);
  consumer_dl_managed_tensor_versioned_t* tensor = (consumer_dl_managed_tensor_versioned_t*)managed;
  if (tensor->version_major != 1u || tensor->version_minor != 0u || tensor->deleter == NULL ||
      tensor->dl_tensor.device.device_type != 1 || tensor->dl_tensor.device.device_id != 0 ||
      tensor->dl_tensor.ndim != 1 || tensor->dl_tensor.shape[0] != result_shape[0]) {
    fprintf(stderr, "installed DLPack managed-tensor fields are inconsistent\n");
    if (tensor->deleter != NULL) {
      tensor->deleter(tensor);
    }
    return 24;
  }
  tensor->deleter(tensor);
  return 0;
}

static xtbloom_const_buffer_t input_buffer(const void* data, size_t size_bytes) {
  xtbloom_const_buffer_t buffer = {data, size_bytes, XTBLOOM_MEMORY_HOST, 0};
  return buffer;
}

static xtbloom_buffer_t output_buffer(void* data, size_t size_bytes) {
  xtbloom_buffer_t buffer = {data, size_bytes, XTBLOOM_MEMORY_HOST, 0};
  return buffer;
}

/* Exercise the installed ABI-v4 validation boundary without a linear-algebra
 * provider. Native periodic CPU forces are released, so deliberately alias a
 * caller-owned input with the output to prove the request is rejected before
 * any caller-owned byte is touched. This runs in smoke mode for both shared
 * and static install consumers. */
static int run_installed_native_lattice_refusal(xtbloom_context_t* context) {
  const int64_t atom_offsets[] = {0, 1};
  const int32_t atomic_numbers[] = {1};
  const double positions[] = {0.0, 0.0, 0.0};
  const double molecular_charges[] = {0.0};
  const int32_t unpaired_electrons[] = {1};
  const double cell[] = {8.0, 0.0, 0.0, 0.0, 9.0, 0.0, 0.0, 0.0, 10.0};
  const int32_t periodic_axes[] = {XTBLOOM_PERIODIC_AXES_XYZ};
  const uint32_t flags_canary = UINT32_C(0xa55a39c6);
  const double energy_canary = -9182.625;
  const int32_t iterations_canary = -123456789;
  const uint8_t converged_canary = UINT8_C(0xa5);
  const xtbloom_status_t status_canary = XTBLOOM_STATUS_INTERNAL_ERROR;

  xtbloom_batch_t batch;
  xtbloom_compute_options_t options;
  xtbloom_batch_result_t result;
  if (xtbloom_batch_init(&batch, sizeof(batch)) != XTBLOOM_STATUS_SUCCESS ||
      xtbloom_compute_options_init(&options, sizeof(options)) != XTBLOOM_STATUS_SUCCESS ||
      xtbloom_batch_result_init(&result, sizeof(result)) != XTBLOOM_STATUS_SUCCESS) {
    return 40;
  }
  batch.batch_size = 1;
  batch.total_atoms = 1;
  batch.atom_offsets = input_buffer(atom_offsets, sizeof(atom_offsets));
  batch.atomic_numbers = input_buffer(atomic_numbers, sizeof(atomic_numbers));
  batch.positions = input_buffer(positions, sizeof(positions));
  batch.molecular_charges = input_buffer(molecular_charges, sizeof(molecular_charges));
  batch.unpaired_electrons = input_buffer(unpaired_electrons, sizeof(unpaired_electrons));
  batch.cell_matrices = input_buffer(cell, sizeof(cell));
  batch.periodic_axes = input_buffer(periodic_axes, sizeof(periodic_axes));
  options.flags = XTBLOOM_COMPUTE_ENERGY | XTBLOOM_COMPUTE_FORCES;

  double energy = energy_canary;
  double forces[3] = {31.0, 32.0, 33.0};
  int32_t iterations = iterations_canary;
  uint8_t converged = converged_canary;
  xtbloom_status_t system_status = status_canary;
  result.flags = flags_canary;
  result.energies = output_buffer(&energy, sizeof(energy));
  result.forces = output_buffer((void*)cell, sizeof(forces));
  result.scc_iterations = output_buffer(&iterations, sizeof(iterations));
  result.scc_converged = output_buffer(&converged, sizeof(converged));
  result.per_system_status = output_buffer(&system_status, sizeof(system_status));

  const xtbloom_status_t alias_status = xtbloom_compute(context, &batch, &options, &result);
  if (alias_status != XTBLOOM_STATUS_INVALID_ARGUMENT || result.flags != flags_canary ||
      energy != energy_canary || iterations != iterations_canary || converged != converged_canary ||
      system_status != status_canary || forces[0] != 31.0 || forces[1] != 32.0 ||
      forces[2] != 33.0) {
    fprintf(stderr,
            "installed native-lattice refusal is not transactional: call=%d flags=0x%08x "
            "energy=%.17g iterations=%d converged=%u system=%d error=%s\n",
            (int)alias_status, (unsigned int)result.flags, energy, (int)iterations,
            (unsigned int)converged, (int)system_status, xtbloom_get_last_error());
    return 41;
  }
  return 0;
}

static int run_installed_gfn2_scc_smoke(xtbloom_context_t* context) {
  const int64_t atom_offsets[] = {0, 2};
  const int32_t atomic_numbers[] = {1, 1};
  const double positions[] = {-0.70, 0.0, 0.0, 0.70, 0.0, 0.0};
  const double molecular_charges[] = {0.0};
  const int32_t unpaired_electrons[] = {0};

  xtbloom_batch_t batch;
  xtbloom_compute_options_t options;
  xtbloom_gfn2_scc_state_info_t info;
  xtbloom_gfn2_scc_state_view_t view;
  xtbloom_gfn2_scc_state_export_t exported;
  xtbloom_gfn2_scc_observation_t observation;
  if (xtbloom_batch_init(&batch, sizeof(batch)) != XTBLOOM_STATUS_SUCCESS ||
      xtbloom_compute_options_init(&options, sizeof(options)) != XTBLOOM_STATUS_SUCCESS ||
      xtbloom_gfn2_scc_state_info_init(&info, sizeof(info)) != XTBLOOM_STATUS_SUCCESS ||
      xtbloom_gfn2_scc_state_view_init(&view, sizeof(view)) != XTBLOOM_STATUS_SUCCESS ||
      xtbloom_gfn2_scc_state_export_init(&exported, sizeof(exported)) != XTBLOOM_STATUS_SUCCESS ||
      xtbloom_gfn2_scc_observation_init(&observation, sizeof(observation)) !=
          XTBLOOM_STATUS_SUCCESS) {
    return 50;
  }
  batch.batch_size = 1;
  batch.total_atoms = 2;
  batch.atom_offsets = input_buffer(atom_offsets, sizeof(atom_offsets));
  batch.atomic_numbers = input_buffer(atomic_numbers, sizeof(atomic_numbers));
  batch.positions = input_buffer(positions, sizeof(positions));
  batch.molecular_charges = input_buffer(molecular_charges, sizeof(molecular_charges));
  batch.unpaired_electrons = input_buffer(unpaired_electrons, sizeof(unpaired_electrons));
  options.flags = XTBLOOM_COMPUTE_ENERGY;

  const xtbloom_buffer_t empty = {NULL, 0, XTBLOOM_MEMORY_HOST, 0};
  if (xtbloom_gfn2_scc_query_state_info(&batch, &options, &info, empty, empty, empty) !=
          XTBLOOM_STATUS_SUCCESS ||
      info.total_shells != 2 || info.total_orbitals != 2 || info.representation_hash == 0u) {
    return 51;
  }
  if (xtbloom_context_get_backend(context) == XTBLOOM_BACKEND_CUDA) {
    xtbloom_batch_result_t result;
    if (xtbloom_batch_result_init(&result, sizeof(result)) != XTBLOOM_STATUS_SUCCESS) {
      return 52;
    }
    double energy_canary = 42.25;
    result.flags = 0x11223344u;
    result.energies = output_buffer(&energy_canary, sizeof(energy_canary));
    if (xtbloom_compute_gfn2_scc(context, &batch, &options, NULL, &result, NULL, NULL) !=
            XTBLOOM_STATUS_NOT_SUPPORTED ||
        energy_canary != 42.25 || result.flags != 0x11223344u) {
      return 53;
    }
  }
  return 0;
}

/* Exercise actual inference through the installed C ABI without requiring a
 * CUDA compiler in the external consumer: the CUDA backend stages these host
 * descriptors and publishes the host result through its public transaction. */
static int run_installed_inference(xtbloom_context_t* context, const char* mode_name,
                                   xtbloom_model_t model) {
  const int64_t atom_offsets[] = {0, 2};
  const int32_t atomic_numbers[] = {1, 1};
  double positions[] = {-0.70, 0.0, 0.0, 0.70, 0.0, 0.0};
  const double molecular_charges[] = {0.0};
  const int32_t unpaired_electrons[] = {0};

  xtbloom_batch_t batch;
  xtbloom_compute_options_t options;
  xtbloom_batch_result_t result;
  if (xtbloom_batch_init(&batch, sizeof(batch)) != XTBLOOM_STATUS_SUCCESS ||
      xtbloom_compute_options_init(&options, sizeof(options)) != XTBLOOM_STATUS_SUCCESS ||
      xtbloom_batch_result_init(&result, sizeof(result)) != XTBLOOM_STATUS_SUCCESS) {
    fprintf(stderr, "installed %s inference descriptor initialization failed: %s\n", mode_name,
            xtbloom_get_last_error());
    return 10;
  }

  batch.batch_size = 1;
  batch.total_atoms = 2;
  batch.atom_offsets = input_buffer(atom_offsets, sizeof(atom_offsets));
  batch.atomic_numbers = input_buffer(atomic_numbers, sizeof(atomic_numbers));
  batch.positions = input_buffer(positions, sizeof(positions));
  batch.molecular_charges = input_buffer(molecular_charges, sizeof(molecular_charges));
  batch.unpaired_electrons = input_buffer(unpaired_electrons, sizeof(unpaired_electrons));

  options.model = model;
  options.flags = XTBLOOM_COMPUTE_ENERGY;

  double energy = NAN;
  int32_t iterations = -1;
  uint8_t converged = 0;
  xtbloom_status_t system_status = XTBLOOM_STATUS_INTERNAL_ERROR;
  result.energies = output_buffer(&energy, sizeof(energy));
  result.scc_iterations = output_buffer(&iterations, sizeof(iterations));
  result.scc_converged = output_buffer(&converged, sizeof(converged));
  result.per_system_status = output_buffer(&system_status, sizeof(system_status));

  const xtbloom_status_t status = xtbloom_compute(context, &batch, &options, &result);
  if (status != XTBLOOM_STATUS_SUCCESS || system_status != XTBLOOM_STATUS_SUCCESS ||
      converged != 1 || iterations <= 0 || !isfinite(energy)) {
    fprintf(stderr,
            "installed %s inference failed: call=%d system=%d converged=%u iterations=%d "
            "energy=%.17g error=%s\n",
            mode_name, (int)status, (int)system_status, (unsigned int)converged, (int)iterations,
            energy, xtbloom_get_last_error());
    return 11;
  }

  if (xtbloom_context_get_backend(context) == XTBLOOM_BACKEND_CUDA) {
    const uint32_t result_flags_canary = UINT32_C(0xa55a39c6);
    xtbloom_request_t* request = NULL;
    xtbloom_request_info_t info;
    energy = NAN;
    iterations = -1;
    converged = 0;
    system_status = XTBLOOM_STATUS_INTERNAL_ERROR;
    result.flags = result_flags_canary;
    if (xtbloom_request_info_init(&info, sizeof(info)) != XTBLOOM_STATUS_SUCCESS ||
        xtbloom_request_create(context, &request) != XTBLOOM_STATUS_SUCCESS || request == NULL ||
        xtbloom_compute_enqueue(context, &batch, &options, &result, request) !=
            XTBLOOM_STATUS_SUCCESS ||
        xtbloom_request_wait(request, &info) != XTBLOOM_STATUS_SUCCESS ||
        info.state != XTBLOOM_REQUEST_COMPLETE ||
        info.completion_status != XTBLOOM_STATUS_SUCCESS || info.result_flags != 0u ||
        result.flags != result_flags_canary || system_status != XTBLOOM_STATUS_SUCCESS ||
        converged != 1 || iterations <= 0 || !isfinite(energy)) {
      fprintf(stderr, "installed %s context enqueue failed: call_error=%s request_error=%s\n",
              mode_name, xtbloom_get_last_error(),
              request == NULL ? "request is NULL" : xtbloom_request_get_error(request));
      xtbloom_request_destroy(request);
      return 18;
    }

    /* A successful async FRESH publishes the strict checkpoint consumed by
     * the next changed-geometry WARM request. Keep the C-only installed
     * consumer independent of CUDA headers while exercising the public ABI. */
    positions[0] -= 0.01;
    positions[3] += 0.0075;
    energy = NAN;
    iterations = -1;
    converged = 0;
    system_status = XTBLOOM_STATUS_INTERNAL_ERROR;
    options.scc_start_mode = XTBLOOM_SCC_START_WARM;
    if (xtbloom_compute_enqueue(context, &batch, &options, &result, request) !=
            XTBLOOM_STATUS_SUCCESS ||
        xtbloom_request_wait(request, &info) != XTBLOOM_STATUS_SUCCESS ||
        info.state != XTBLOOM_REQUEST_COMPLETE ||
        info.completion_status != XTBLOOM_STATUS_SUCCESS || info.result_flags != 0u ||
        result.flags != result_flags_canary || system_status != XTBLOOM_STATUS_SUCCESS ||
        converged != 1 || iterations <= 0 || !isfinite(energy)) {
      fprintf(stderr, "installed %s context async WARM failed: call_error=%s\n", mode_name,
              xtbloom_get_last_error());
      fprintf(stderr, "installed %s context async WARM request_error=%s\n", mode_name,
              xtbloom_request_get_error(request));
      xtbloom_request_destroy(request);
      return 25;
    }
    xtbloom_request_destroy(request);
    /* Plan creation below owns an independent cache. Reset the per-call
     * policy so its first compute establishes that cache with FRESH. */
    options.scc_start_mode = XTBLOOM_SCC_START_FRESH;
  }

  /* Exercise the GFN2-only ABI-v3 electric-field attachment and ABI-v2 dipole
   * outlet through either installed backend. The CUDA coordinate deliberately
   * uses host descriptors and results so this C-only consumer also proves the
   * installed public staging/publication bridge without CUDA headers. The
   * released field block is 32 bytes: int32 block_version=1, int32 reserved=0,
   * and three doubles in atomic units. */
  if (model == XTBLOOM_MODEL_GFN2_XTB) {
    const uint32_t field_flags =
        XTBLOOM_COMPUTE_ENERGY | XTBLOOM_COMPUTE_FORCES | XTBLOOM_COMPUTE_DIPOLE_MOMENTS;
    uint8_t payload[32];
    memset(payload, 0, sizeof(payload));
    {
      const int32_t version = 1;
      const double efield[3] = {0.001, 0.002, -0.0015};
      memcpy(payload, &version, sizeof(version));
      memcpy(payload + 8, efield, sizeof(efield));
    }
    xtbloom_interaction_t interaction;
    memset(&interaction, 0, sizeof(interaction));
    interaction.type = XTBLOOM_INTERACTION_ELECTRIC_FIELD;
    interaction.system_index = 0;
    interaction.payload_offset = 0;
    interaction.payload_size = sizeof(payload);
    double field_forces[6] = {NAN, NAN, NAN, NAN, NAN, NAN};
    double dipole[3] = {NAN, NAN, NAN};
    xtbloom_batch_t field_batch = batch;
    xtbloom_compute_options_t field_options = options;
    xtbloom_batch_result_t field_result = result;
    field_options.flags = field_flags;
    field_batch.total_interactions = 1;
    field_batch.interaction_descriptors = input_buffer(&interaction, sizeof(interaction));
    field_batch.interaction_payload = input_buffer(payload, sizeof(payload));
    field_result.forces = output_buffer(field_forces, sizeof(field_forces));
    field_result.dipole_moments = output_buffer(dipole, sizeof(dipole));
    energy = NAN;
    iterations = -1;
    converged = 0;
    system_status = XTBLOOM_STATUS_INTERNAL_ERROR;
    const xtbloom_status_t field_status =
        xtbloom_compute(context, &field_batch, &field_options, &field_result);
    if (field_status != XTBLOOM_STATUS_SUCCESS || system_status != XTBLOOM_STATUS_SUCCESS ||
        converged != 1 || iterations <= 0 || !isfinite(energy)) {
      fprintf(stderr,
              "installed %s electric-field inference failed: call=%d system=%d flags=0x%08x "
              "converged=%u iterations=%d energy=%.17g force0=%.17g dipole0=%.17g error=%s\n",
              mode_name, (int)field_status, (int)system_status, (unsigned int)field_result.flags,
              (unsigned int)converged, (int)iterations, energy, field_forces[0], dipole[0],
              xtbloom_get_last_error());
      return 11;
    }
    if (!(field_result.flags & XTBLOOM_RESULT_DIPOLE_MOMENTS)) {
      fprintf(stderr, "installed %s dipole publication flag not set\n", mode_name);
      return 11;
    }
    for (int component = 0; component < 6; ++component) {
      if (!isfinite(field_forces[component])) {
        fprintf(stderr, "installed %s electric-field forces are not finite\n", mode_name);
        return 11;
      }
    }
    for (int component = 0; component < 3; ++component) {
      if (!isfinite(dipole[component])) {
        fprintf(stderr, "installed %s dipole moments are not finite\n", mode_name);
        return 11;
      }
    }
    if (xtbloom_context_get_backend(context) == XTBLOOM_BACKEND_CPU) {
      double export_qsh[2] = {NAN, NAN};
      double export_dip[6] = {NAN, NAN, NAN, NAN, NAN, NAN};
      double export_quad[12];
      memset(export_quad, 0, sizeof(export_quad));
      xtbloom_gfn2_scc_state_export_t exported;
      if (xtbloom_gfn2_scc_state_export_init(&exported, sizeof(exported)) !=
          XTBLOOM_STATUS_SUCCESS) {
        return 54;
      }
      exported.shell_charges = output_buffer(export_qsh, sizeof(export_qsh));
      exported.atomic_dipoles = output_buffer(export_dip, sizeof(export_dip));
      exported.atomic_quadrupoles = output_buffer(export_quad, sizeof(export_quad));
      double tx_energy = NAN;
      int32_t tx_iters = -1;
      uint8_t tx_conv = 0;
      xtbloom_status_t tx_status = XTBLOOM_STATUS_INTERNAL_ERROR;
      xtbloom_batch_result_t tx_result;
      if (xtbloom_batch_result_init(&tx_result, sizeof(tx_result)) != XTBLOOM_STATUS_SUCCESS) {
        return 54;
      }
      tx_result.energies = output_buffer(&tx_energy, sizeof(tx_energy));
      tx_result.scc_iterations = output_buffer(&tx_iters, sizeof(tx_iters));
      tx_result.scc_converged = output_buffer(&tx_conv, sizeof(tx_conv));
      tx_result.per_system_status = output_buffer(&tx_status, sizeof(tx_status));
      if (xtbloom_compute_gfn2_scc(context, &batch, &options, NULL, &tx_result, &exported, NULL) !=
              XTBLOOM_STATUS_SUCCESS ||
          exported.valid != 1u || tx_conv != 1u || !isfinite(tx_energy)) {
        fprintf(stderr, "installed CPU GFN2 SCC export failed: %s\n", xtbloom_get_last_error());
        return 55;
      }
      xtbloom_gfn2_scc_state_view_t replay;
      xtbloom_gfn2_scc_observation_t obs;
      if (xtbloom_gfn2_scc_state_view_init(&replay, sizeof(replay)) != XTBLOOM_STATUS_SUCCESS ||
          xtbloom_gfn2_scc_observation_init(&obs, sizeof(obs)) != XTBLOOM_STATUS_SUCCESS) {
        return 56;
      }
      replay.schema_version = exported.schema_version;
      replay.model = exported.model;
      replay.batch_size = exported.batch_size;
      replay.total_atoms = exported.total_atoms;
      replay.total_shells = exported.total_shells;
      replay.total_orbitals = exported.total_orbitals;
      replay.total_spin_shells = exported.total_spin_shells;
      replay.total_spin_atoms = exported.total_spin_atoms;
      replay.representation_hash = exported.representation_hash;
      replay.shell_charges = input_buffer(export_qsh, sizeof(export_qsh));
      replay.atomic_dipoles = input_buffer(export_dip, sizeof(export_dip));
      replay.atomic_quadrupoles = input_buffer(export_quad, sizeof(export_quad));
      double rms1 = 1.0;
      obs.first_residual_rms = output_buffer(&rms1, sizeof(rms1));
      double replay_energy = NAN;
      tx_result.energies = output_buffer(&replay_energy, sizeof(replay_energy));
      tx_iters = -1;
      tx_conv = 0;
      tx_status = XTBLOOM_STATUS_INTERNAL_ERROR;
      if (xtbloom_compute_gfn2_scc(context, &batch, &options, &replay, &tx_result, NULL, &obs) !=
              XTBLOOM_STATUS_SUCCESS ||
          tx_conv != 1u || !(rms1 < options.charge_tolerance) ||
          !(fabs(replay_energy - tx_energy) < options.energy_tolerance)) {
        fprintf(stderr, "installed CPU GFN2 SCC replay failed: %s\n", xtbloom_get_last_error());
        return 57;
      }
    }
  }

  /* Exercise the installed fixed-topology plan and workspace-query ABI. */
  const xtbloom_backend_t backend = xtbloom_context_get_backend(context);
  xtbloom_plan_t* plan = NULL;
  if (xtbloom_plan_create(context, &batch, &options, &plan) != XTBLOOM_STATUS_SUCCESS ||
      plan == NULL) {
    fprintf(stderr, "installed %s plan creation failed: %s\n", mode_name, xtbloom_get_last_error());
    return 12;
  }
  if (backend == XTBLOOM_BACKEND_CPU) {
    xtbloom_request_t* request = NULL;
    if (xtbloom_request_create(context, &request) != XTBLOOM_STATUS_SUCCESS || request == NULL ||
        xtbloom_plan_compute_enqueue(plan, NULL, NULL, NULL, request) !=
            XTBLOOM_STATUS_NOT_SUPPORTED) {
      fprintf(stderr, "installed %s plan request probe failed: %s\n", mode_name,
              xtbloom_get_last_error());
      xtbloom_request_destroy(request);
      xtbloom_plan_destroy(plan);
      return 17;
    }
    xtbloom_request_destroy(request);
  }
  xtbloom_workspace_query_t workspace;
  if (xtbloom_workspace_query_init(&workspace, sizeof(workspace)) != XTBLOOM_STATUS_SUCCESS) {
    fprintf(stderr, "installed %s workspace-query init failed: %s\n", mode_name,
            xtbloom_get_last_error());
    xtbloom_plan_destroy(plan);
    return 13;
  }
  workspace.compute_flags = XTBLOOM_COMPUTE_ENERGY;
  if (xtbloom_plan_query_workspace(plan, &workspace) != XTBLOOM_STATUS_SUCCESS) {
    fprintf(stderr, "installed %s workspace query failed: %s\n", mode_name,
            xtbloom_get_last_error());
    xtbloom_plan_destroy(plan);
    return 14;
  }
  const int device_workspace_invalid =
      backend == XTBLOOM_BACKEND_CUDA
          ? workspace.device_required_bytes == 0u || workspace.device_required_alignment == 0u
          : workspace.device_required_bytes != 0u || workspace.device_required_alignment != 1u;
  if (workspace.host_required_bytes == 0u || workspace.host_required_alignment == 0u ||
      device_workspace_invalid) {
    fprintf(stderr, "installed %s workspace query returned inconsistent sizes\n", mode_name);
    xtbloom_plan_destroy(plan);
    return 15;
  }
  /* Repeated changed-geometry plan calls must succeed like the convenience path. */
  energy = NAN;
  iterations = -1;
  converged = 0;
  system_status = XTBLOOM_STATUS_INTERNAL_ERROR;
  if (xtbloom_plan_compute(plan, &batch, &options, &result) != XTBLOOM_STATUS_SUCCESS ||
      system_status != XTBLOOM_STATUS_SUCCESS || converged != 1 || iterations <= 0 ||
      !isfinite(energy)) {
    fprintf(stderr, "installed %s plan inference failed: %s\n", mode_name,
            xtbloom_get_last_error());
    xtbloom_plan_destroy(plan);
    return 16;
  }
  /* The installed plan owns a cache distinct from the context convenience
   * cache. Prove that both published CPU models establish and consume their
   * own strict WARM checkpoint through the installed ABI. */
  if (backend == XTBLOOM_BACKEND_CPU) {
    positions[0] -= 0.002;
    positions[3] += 0.002;
    energy = NAN;
    iterations = -1;
    converged = 0;
    system_status = XTBLOOM_STATUS_INTERNAL_ERROR;
    options.scc_start_mode = XTBLOOM_SCC_START_WARM;
    if (xtbloom_plan_compute(plan, &batch, &options, &result) != XTBLOOM_STATUS_SUCCESS ||
        system_status != XTBLOOM_STATUS_SUCCESS || converged != 1 || iterations <= 0 ||
        !isfinite(energy)) {
      fprintf(stderr, "installed %s plan WARM inference failed: %s\n", mode_name,
              xtbloom_get_last_error());
      xtbloom_plan_destroy(plan);
      return 26;
    }
  }
  xtbloom_plan_destroy(plan);
  return 0;
}

/* Verify installed native 3D periodic GFN2 energy, forces, and symmetric
 * strain derivatives through the public C ABI without requiring CUDA headers
 * in the consumer. */
static int run_installed_native_periodic_inference(xtbloom_context_t* context,
                                                   const char* mode_name) {
  const int64_t atom_offsets[] = {0, 3};
  const int32_t atomic_numbers[] = {8, 1, 1};
  const double positions[] = {
      2.1, 2.4, 2.7, 3.53233673, 2.4, 3.81003652, 0.66766327, 2.4, 3.81003652,
  };
  const double molecular_charges[] = {0.0};
  const int32_t unpaired_electrons[] = {0};
  const double cell[] = {11.7, 0.0, 0.0, 0.0, 12.9, 0.0, 0.0, 0.0, 14.3};
  const int32_t periodic_axes[] = {XTBLOOM_PERIODIC_AXES_XYZ};

  xtbloom_batch_t batch;
  xtbloom_compute_options_t options;
  xtbloom_batch_result_t result;
  if (xtbloom_batch_init(&batch, sizeof(batch)) != XTBLOOM_STATUS_SUCCESS ||
      xtbloom_compute_options_init(&options, sizeof(options)) != XTBLOOM_STATUS_SUCCESS ||
      xtbloom_batch_result_init(&result, sizeof(result)) != XTBLOOM_STATUS_SUCCESS) {
    fprintf(stderr, "installed %s init failed: %s\n", mode_name, xtbloom_get_last_error());
    return 40;
  }
  batch.batch_size = 1;
  batch.total_atoms = 3;
  batch.atom_offsets = input_buffer(atom_offsets, sizeof(atom_offsets));
  batch.atomic_numbers = input_buffer(atomic_numbers, sizeof(atomic_numbers));
  batch.positions = input_buffer(positions, sizeof(positions));
  batch.molecular_charges = input_buffer(molecular_charges, sizeof(molecular_charges));
  batch.unpaired_electrons = input_buffer(unpaired_electrons, sizeof(unpaired_electrons));
  batch.cell_matrices = input_buffer(cell, sizeof(cell));
  batch.periodic_axes = input_buffer(periodic_axes, sizeof(periodic_axes));

  options.model = XTBLOOM_MODEL_GFN2_XTB;
  options.flags = XTBLOOM_COMPUTE_ENERGY | XTBLOOM_COMPUTE_FORCES | XTBLOOM_COMPUTE_ATOMIC_CHARGES |
                  XTBLOOM_COMPUTE_STRAIN_DERIVATIVES;

  double energy = NAN;
  double forces[9];
  double charges[3];
  double strain[9];
  int32_t iterations = -1;
  uint8_t converged = 0;
  xtbloom_status_t system_status = XTBLOOM_STATUS_INTERNAL_ERROR;
  for (int i = 0; i < 9; ++i) {
    forces[i] = NAN;
    strain[i] = NAN;
  }
  for (int i = 0; i < 3; ++i) charges[i] = NAN;
  result.energies = output_buffer(&energy, sizeof(energy));
  result.forces = output_buffer(forces, sizeof(forces));
  result.atomic_charges = output_buffer(charges, sizeof(charges));
  result.strain_derivatives = output_buffer(strain, sizeof(strain));
  result.scc_iterations = output_buffer(&iterations, sizeof(iterations));
  result.scc_converged = output_buffer(&converged, sizeof(converged));
  result.per_system_status = output_buffer(&system_status, sizeof(system_status));

  if (xtbloom_compute(context, &batch, &options, &result) != XTBLOOM_STATUS_SUCCESS ||
      system_status != XTBLOOM_STATUS_SUCCESS || converged != 1 || iterations <= 0 ||
      !isfinite(energy) || (result.flags & XTBLOOM_RESULT_STRAIN_DERIVATIVES) == 0u) {
    fprintf(stderr, "installed %s compute failed: %s\n", mode_name, xtbloom_get_last_error());
    return 41;
  }
  for (int i = 0; i < 9; ++i) {
    if (!isfinite(forces[i]) || !isfinite(strain[i])) {
      fprintf(stderr, "installed %s produced non-finite force or strain\n", mode_name);
      return 42;
    }
  }
  if (fabs(strain[1] - strain[3]) > 1.0e-12 || fabs(strain[2] - strain[6]) > 1.0e-12 ||
      fabs(strain[5] - strain[7]) > 1.0e-12) {
    fprintf(stderr, "installed %s strain tensor is not symmetric\n", mode_name);
    return 43;
  }
  return 0;
}

static int parse_mode(int argc, char** argv, consumer_mode_t* mode) {
  if (argc == 1 || (argc == 2 && strcmp(argv[1], "smoke") == 0)) {
    *mode = CONSUMER_MODE_SMOKE;
    return 1;
  }
  if (argc == 2 && strcmp(argv[1], "cpu") == 0) {
    *mode = CONSUMER_MODE_CPU;
    return 1;
  }
  if (argc == 2 && strcmp(argv[1], "cuda") == 0) {
    *mode = CONSUMER_MODE_CUDA;
    return 1;
  }
  fprintf(stderr, "usage: %s [smoke|cpu|cuda]\n", argv[0]);
  return 0;
}

int main(int argc, char** argv) {
  if (strcmp(xtbloom_version_string(), XTBLOOM_VERSION_STRING) != 0) {
    fprintf(stderr, "installed product-version header and C API disagree\n");
    return 2;
  }

  consumer_mode_t mode;
  if (!parse_mode(argc, argv, &mode)) {
    return 1;
  }

  xtbloom_compute_options_t compute_options;
  if (xtbloom_compute_options_init(&compute_options, sizeof(compute_options)) !=
          XTBLOOM_STATUS_SUCCESS ||
      compute_options.scc_start_mode != XTBLOOM_SCC_START_FRESH ||
      compute_options.reserved_v2 != 0 ||
      compute_options.scc_mixer != XTBLOOM_SCC_MIXER_MODIFIED_BROYDEN ||
      compute_options.scc_mixer_history != 8 || compute_options.scc_mixer_damping != 0.4 ||
      compute_options.determinism != XTBLOOM_DETERMINISM_DEFAULT ||
      compute_options.reserved_v3 != 0) {
    fprintf(stderr, "installed compute-options ABI-v3 defaults are incorrect\n");
    return 1;
  }

  xtbloom_context_options_t options;
  if (xtbloom_context_options_init(&options, sizeof(options)) != XTBLOOM_STATUS_SUCCESS) {
    fprintf(stderr, "%s\n", xtbloom_get_last_error());
    return 2;
  }
  options.backend = mode == CONSUMER_MODE_CUDA ? XTBLOOM_BACKEND_CUDA : XTBLOOM_BACKEND_CPU;

  xtbloom_context_t* context = NULL;
  if (xtbloom_context_create(&options, &context) != XTBLOOM_STATUS_SUCCESS) {
    fprintf(stderr, "%s\n", xtbloom_get_last_error());
    return 3;
  }
  if (xtbloom_context_get_backend(context) != options.backend) {
    fprintf(stderr, "installed consumer selected an unexpected backend\n");
    xtbloom_context_destroy(context);
    return 4;
  }

  const int lattice_status = run_installed_native_lattice_refusal(context);
  if (lattice_status != 0) {
    xtbloom_context_destroy(context);
    return lattice_status;
  }

  const int request_status = run_installed_request_shell(context);
  if (request_status != 0) {
    fprintf(stderr, "installed request ABI shell failed (%d): %s\n", request_status,
            xtbloom_get_last_error());
    xtbloom_context_destroy(context);
    return request_status;
  }

  const int gfn2_scc_smoke_status = run_installed_gfn2_scc_smoke(context);
  if (gfn2_scc_smoke_status != 0) {
    fprintf(stderr, "installed GFN2 SCC smoke failed (%d): %s\n", gfn2_scc_smoke_status,
            xtbloom_get_last_error());
    xtbloom_context_destroy(context);
    return gfn2_scc_smoke_status;
  }

  int inference_status = 0;
  if (mode != CONSUMER_MODE_SMOKE) {
    inference_status = run_installed_inference(
        context, mode == CONSUMER_MODE_CUDA ? "CUDA GFN2" : "CPU GFN2", XTBLOOM_MODEL_GFN2_XTB);
    if (inference_status == 0) {
      inference_status = run_installed_inference(
          context, mode == CONSUMER_MODE_CUDA ? "CUDA GFN1" : "CPU GFN1", XTBLOOM_MODEL_GFN1_XTB);
    }
    if (inference_status == 0) {
      inference_status = run_installed_native_periodic_inference(
          context, mode == CONSUMER_MODE_CUDA ? "CUDA GFN2 periodic" : "CPU GFN2 periodic");
    }
  }
  xtbloom_context_destroy(context);
  if (inference_status != 0) {
    return inference_status;
  }
  return run_installed_result_owner();
}
