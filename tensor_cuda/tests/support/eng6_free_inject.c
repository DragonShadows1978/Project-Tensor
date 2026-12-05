/* ENG6 G3 instrument (orders/ENG6_OPERAND_CONTRACTS.md; ENG6-F1 F07): an LD_PRELOAD shim that makes the next
 * cudaFree or cudaFreeAsync, once armed, fail with a genuine non-sticky runtime error instead of freeing.
 *
 * eng6_arm_free(0) arms the next cudaFree, eng6_arm_free(1) the next cudaFreeAsync, with kind 0;
 * eng6_arm_free_kind(which, kind) chooses the error: kind 0 calls the real cudaSetDevice with an invalid ordinal
 * (cudaErrorInvalidDevice), kind 1 the real cudaMemcpy with an invalid direction (cudaErrorInvalidMemcpyDirection).
 * The armed call does not free (the block is leaked); it returns that real call's status, then reads the calling
 * thread's last-error slot with the real cudaPeekAtLastError (which does not reset it). There is no fallback: when a
 * real symbol is missing nothing fires and eng6_free_missing() is nonzero. eng6_free_fired() counts fires;
 * eng6_free_code_at(i) / eng6_free_slot_at(i) give fire i's returned status and slot reading (i < 4).
 * Every other call is forwarded unchanged.
 *
 * Prior art: LD_PRELOAD interposition with dlsym(RTLD_NEXT), and the libcudart RTLD_NOLOAD lookup, as in ENG3's
 * cudart_count.c (this repo); fault injection by library interposition (LFI, Marinescu and Candea, 2009 --
 * unverified, lead to check: "library fault injection LFI interposition"). Ours: producing the failure through a real
 * runtime call so the last-error slot holds it, and reading the slot back. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stddef.h>

typedef int (*free_fn)(void*);
typedef int (*free_async_fn)(void*, void*);
typedef int (*set_device_fn)(int);
typedef int (*memcpy_fn)(void*, const void*, size_t, int);
typedef int (*peek_fn)(void);

static volatile int g_armed[2];
static volatile int g_kind[2];
static volatile int g_fired = 0;
static volatile int g_missing = 0;
static volatile int g_code[4];
static volatile int g_slot[4];

static void* real_sym(const char* n) {
  void* p = dlsym(RTLD_NEXT, n);
  if (p) return p;
  void* h = dlopen("libcudart.so.12", RTLD_LAZY | RTLD_NOLOAD);
  return h ? dlsym(h, n) : 0;
}

void eng6_arm_free_kind(int which, int kind) {
  if ((which == 0 || which == 1) && (kind == 0 || kind == 1)) {
    g_kind[which] = kind;
    g_armed[which] = 1;
  }
}
void eng6_arm_free(int which) { eng6_arm_free_kind(which, 0); }
int eng6_free_fired(void) { return g_fired; }
int eng6_free_missing(void) { return g_missing; }
int eng6_free_code_at(int i) { return (i >= 0 && i < 4) ? g_code[i] : -1; }
int eng6_free_slot_at(int i) { return (i >= 0 && i < 4) ? g_slot[i] : -1; }
int eng6_free_code(void) { return g_fired > 0 ? eng6_free_code_at(g_fired - 1) : 0; }

static int inject(int kind, int* fired) {
  set_device_fn set_dev = (set_device_fn)real_sym("cudaSetDevice");
  memcpy_fn mcp = (memcpy_fn)real_sym("cudaMemcpy");
  peek_fn peek = (peek_fn)real_sym("cudaPeekAtLastError");
  if (!peek || (kind == 0 && !set_dev) || (kind == 1 && !mcp)) {
    g_missing += 1;
    *fired = 0;
    return 0;
  }
  int a = 0, b = 0;
  int e = kind == 0 ? set_dev(1 << 20) : mcp(&a, &b, sizeof(int), 99);
  int s = peek();
  if (g_fired < 4) {
    g_code[g_fired] = e;
    g_slot[g_fired] = s;
  }
  g_fired += 1;
  *fired = 1;
  return e;
}

int cudaFree(void* p) {
  static free_fn real = 0;
  if (!real) real = (free_fn)real_sym("cudaFree");
  if (g_armed[0]) {
    int fired = 0;
    g_armed[0] = 0;
    int e = inject(g_kind[0], &fired);
    if (fired) return e;
  }
  return real(p);
}

int cudaFreeAsync(void* p, void* stream) {
  static free_async_fn real = 0;
  if (!real) real = (free_async_fn)real_sym("cudaFreeAsync");
  if (g_armed[1]) {
    int fired = 0;
    g_armed[1] = 0;
    int e = inject(g_kind[1], &fired);
    if (fired) return e;
  }
  return real(p, stream);
}
