/* SPDX-License-Identifier: MIT
 *
 * Regression test for concurrent slab BO unmap double-vkUnmapMemory race and
 * mapped_vram underflow in zink_bo_unmap(), plus destroy-time unmapping in
 * zink_bo_destroy().
 */
#include <inttypes.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "util/list.h"
#include "util/u_atomic.h"
#include "util/u_memory.h"

#include "zink_bo.h"
#include "zink_screen.h"

static unsigned failures;

#define EXPECT(cond, fmt, ...)                                                 \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL %s:%d: " fmt "\n", __FILE__, __LINE__,          \
                 ##__VA_ARGS__);                                               \
         failures++;                                                           \
      }                                                                        \
   } while (0)

static uint8_t g_fake_mem[4096];
static int g_map_calls;
static int g_unmap_calls;
static int g_free_calls;

static VKAPI_ATTR VkResult VKAPI_CALL
mock_map_memory(VkDevice device, VkDeviceMemory memory, VkDeviceSize offset,
                VkDeviceSize size, VkMemoryMapFlags flags, void **ppData)
{
   p_atomic_inc(&g_map_calls);
   *ppData = g_fake_mem;
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL
mock_unmap_memory(VkDevice device, VkDeviceMemory memory)
{
   p_atomic_inc(&g_unmap_calls);
}

static VKAPI_ATTR void VKAPI_CALL
mock_free_memory(VkDevice device, VkDeviceMemory memory,
                 const VkAllocationCallbacks *pAllocator)
{
   p_atomic_inc(&g_free_calls);
}

struct unmap_args {
   struct zink_screen *screen;
   struct zink_bo *bo;
};

static void *
unmap_worker(void *arg)
{
   struct unmap_args *a = arg;
   zink_bo_unmap(a->screen, a->bo);
   return NULL;
}

static void
wait_map_count_zero(struct zink_bo *real)
{
   while (p_atomic_read(&real->u.real.map_count) != 0)
      sched_yield();
}

int
main(void)
{
   struct zink_screen *screen = calloc(1, sizeof(*screen));
   if (!screen) {
      fprintf(stderr, "OOM\n");
      return 1;
   }

   screen->vk.MapMemory = mock_map_memory;
   screen->vk.UnmapMemory = mock_unmap_memory;
   screen->vk.FreeMemory = mock_free_memory;
   zink_debug |= ZINK_DEBUG_MAP;

   /* Case 3A: Deterministic two-thread slab BO unmap interleaving */
   struct zink_bo real = {0};
   real.type = ZINK_BO_REAL;
   real.mem = (VkDeviceMemory)(uintptr_t)0x1111;
   real.base.size = sizeof(g_fake_mem);
   simple_mtx_init(&real.lock, mtx_plain);

   struct zink_bo sub_a = {0};
   sub_a.type = ZINK_BO_SLAB;
   sub_a.u.slab.real = &real;
   sub_a.offset = 0;

   struct zink_bo sub_b = {0};
   sub_b.type = ZINK_BO_SLAB;
   sub_b.u.slab.real = &real;
   sub_b.offset = 256;

   void *ptr_a = zink_bo_map(screen, &sub_a);
   EXPECT(ptr_a == g_fake_mem, "3A: unexpected sub_a map pointer %p", ptr_a);
   EXPECT(p_atomic_read(&g_map_calls) == 1, "3A: expected 1 MapMemory, got %d",
          p_atomic_read(&g_map_calls));
   EXPECT(screen->mapped_vram == sizeof(g_fake_mem),
          "3A: expected mapped_vram=%zu, got %" PRIu64,
          sizeof(g_fake_mem), screen->mapped_vram);

   /* Hold real.lock so both unmap workers pass p_atomic_dec_zero() before locking */
   zink_bo_lock_mem(&real);

   struct unmap_args args_a = { .screen = screen, .bo = &sub_a };
   pthread_t t1, t2;
   EXPECT(pthread_create(&t1, NULL, unmap_worker, &args_a) == 0,
          "3A: pthread_create t1 failed");
   wait_map_count_zero(&real);

   /* Fast-path lockless remap on sibling slab BO while cpu_ptr is still non-NULL */
   void *ptr_b = zink_bo_map(screen, &sub_b);
   EXPECT(ptr_b == g_fake_mem + 256, "3A: unexpected sub_b map pointer %p", ptr_b);
   EXPECT(p_atomic_read(&g_map_calls) == 1,
          "3A: fast-path remap should not call MapMemory again, got %d",
          p_atomic_read(&g_map_calls));

   struct unmap_args args_b = { .screen = screen, .bo = &sub_b };
   EXPECT(pthread_create(&t2, NULL, unmap_worker, &args_b) == 0,
          "3A: pthread_create t2 failed");
   wait_map_count_zero(&real);

   /* Release lock: both threads enter zink_bo_unmap's critical section with map_count == 0 */
   zink_bo_unlock_mem(&real);
   pthread_join(t1, NULL);
   pthread_join(t2, NULL);

   EXPECT(p_atomic_read(&g_unmap_calls) == 1,
          "3A: double vkUnmapMemory race! expected 1 UnmapMemory, got %d",
          p_atomic_read(&g_unmap_calls));
   EXPECT(screen->mapped_vram == 0,
          "3A: mapped_vram corrupted/underflowed: %" PRIu64 " (expected 0)",
          screen->mapped_vram);
   EXPECT(real.u.real.cpu_ptr == NULL, "3A: cpu_ptr should be NULL after unmap");
   EXPECT(real.u.real.map_count == 0, "3A: map_count should be 0, got %d",
          real.u.real.map_count);

   simple_mtx_destroy(&real.lock);

   /* Case 3B: zink_bo_destroy() on a still-mapped real BO must still unmap once */
   p_atomic_set(&g_map_calls, 0);
   p_atomic_set(&g_unmap_calls, 0);
   p_atomic_set(&g_free_calls, 0);
   screen->mapped_vram = 0;

   struct zink_bo *destroy_bo = CALLOC_STRUCT(zink_bo);
   EXPECT(destroy_bo != NULL, "3B: allocation failed");
   if (destroy_bo) {
      destroy_bo->type = ZINK_BO_REAL;
      destroy_bo->mem = (VkDeviceMemory)(uintptr_t)0x2222;
      destroy_bo->base.size = sizeof(g_fake_mem);
      destroy_bo->u.real.use_reusable_pool = false;
      list_inithead(&destroy_bo->u.real.exports);
      simple_mtx_init(&destroy_bo->u.real.export_lock, mtx_plain);
      simple_mtx_init(&destroy_bo->lock, mtx_plain);

      void *ptr = zink_bo_map(screen, destroy_bo);
      EXPECT(ptr == g_fake_mem, "3B: unexpected map pointer %p", ptr);
      zink_bo_destroy(screen, destroy_bo);

      EXPECT(p_atomic_read(&g_unmap_calls) == 1,
             "3B: zink_bo_destroy() expected 1 UnmapMemory, got %d",
             p_atomic_read(&g_unmap_calls));
      EXPECT(p_atomic_read(&g_free_calls) == 1,
             "3B: zink_bo_destroy() expected 1 FreeMemory, got %d",
             p_atomic_read(&g_free_calls));
      EXPECT(screen->mapped_vram == 0,
             "3B: zink_bo_destroy() mapped_vram=%" PRIu64 " (expected 0)",
             screen->mapped_vram);
   }

   free(screen);

   if (failures) {
      fprintf(stderr, "FAIL zink_bo_unmap_test: %u failure(s)\n", failures);
      return 1;
   }
   printf("PASS zink_bo_unmap_test\n");
   return 0;
}
