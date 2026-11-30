/* ENG6 G3 instrument (orders/ENG6_OPERAND_CONTRACTS.md): an LD_PRELOAD shim that makes the next cudaFree or
 * cudaFreeAsync, once armed, fail with a genuine non-sticky runtime error instead of freeing.
 *
 * eng6_arm_free(0) arms the next cudaFree, eng6_arm_free(1) the next cudaFreeAsync. The armed call does not free
 * (the block is leaked): it calls the real cudaSetDevice with an invalid ordinal, which returns
 * cudaErrorInvalidDevice and records it in the calling thread's last-error slot exactly as a failed runtime call does,
 * and returns that status. eng6_free_fired() reports whether it fired, eng6_free_code() the status returned.
 * Every other call is forwarded unchanged.
 *
 * Prior art: LD_PRELOAD interposition with dlsym(RTLD_NEXT), and the libcudart RTLD_NOLOAD fallback, as in ENG3's
 * cudart_count.c (this repo); fault injection by library interposition (LFI, Marinescu and Candea, 2009 --
 * unverified, lead to check: "library fault injection LFI interposition"). Ours: producing the failure through a real
 * runtime call so the last-error slot holds it. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stddef.h>

typedef int (*free_fn)(void*);
typedef int (*free_async_fn)(void*, void*);
typedef int (*set_device_fn)(int);

static volatile int g_armed[2];
static volatile int g_fired = 0;
static volatile int g_code = 0;

static void* real_sym(const char* n) {
  void* p = dlsym(RTLD_NEXT, n);
  if (p) return p;
  void* h = dlopen("libcudart.so.12", RTLD_LAZY | RTLD_NOLOAD);
  return h ? dlsym(h, n) : 0;
}

void eng6_arm_free(int which) {
  if (which == 0 || which == 1) g_armed[which] = 1;
}
int eng6_free_fired(void) { return g_fired; }
int eng6_free_code(void) { return g_code; }

static int inject(void) {
  static set_device_fn set_dev = 0;
  if (!set_dev) set_dev = (set_device_fn)real_sym("cudaSetDevice");
  int e = set_dev ? set_dev(1 << 20) : 101;
  g_fired += 1;
  g_code = e;
  return e;
}

int cudaFree(void* p) {
  static free_fn real = 0;
  if (g_armed[0]) {
    g_armed[0] = 0;
    return inject();
  }
  if (!real) real = (free_fn)real_sym("cudaFree");
  return real(p);
}

int cudaFreeAsync(void* p, void* stream) {
  static free_async_fn real = 0;
  if (g_armed[1]) {
    g_armed[1] = 0;
    return inject();
  }
  if (!real) real = (free_async_fn)real_sym("cudaFreeAsync");
  return real(p, stream);
}
