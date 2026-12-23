/* Companion stand-in functions for ENG9B-REV2 CPU probes (loaded alongside eng8_fakert.so).
 * Interposes cudaDriverGetVersion and cudaEventQuery so driver-version-0 and device-present exit paths can be
 * exercised deterministically on CPU with CUDA_VISIBLE_DEVICES=99.
 *
 * Prior art: LD_PRELOAD interposition (ENG8-A eng8_fakert.c, this repo); CUDA 12.6 Runtime API.
 * No other prior art known to me.
 */
#include <cuda_runtime_api.h>

extern int eng8_arm(const char* name, int nth, int code);

static int g_drv_ver = 12060;
static cudaError_t g_drv_rc = cudaSuccess;
static cudaError_t g_evq_rc = cudaSuccess;

void rev2_set_driver_version(int rc, int ver) {
  g_drv_rc = (cudaError_t)rc;
  g_drv_ver = ver;
}

void rev2_set_event_query(int rc) {
  g_evq_rc = (cudaError_t)rc;
}

cudaError_t cudaDriverGetVersion(int* driverVersion) {
  if (g_drv_rc != cudaSuccess) {
    /* Use cudaMemset arm slot trick or return g_drv_rc; to also set eng8_fakert's thread slot,
     * callers arm cudaDriverGetVersion via rev2 or trigger a slot error if desired. */
    return g_drv_rc;
  }
  if (driverVersion) *driverVersion = g_drv_ver;
  return cudaSuccess;
}

cudaError_t cudaEventQuery(cudaEvent_t event) {
  (void)event;
  return g_evq_rc;
}
