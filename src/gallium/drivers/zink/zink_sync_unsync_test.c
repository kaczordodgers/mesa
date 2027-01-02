/* SPDX-License-Identifier: MIT
 *
 * Regression test for unsynchronized image barriers under
 * VK_KHR_unified_image_layouts (general_layout):
 *  - UNDEFINED -> GENERAL unsync barriers must mark has_unsync, unordered_read,
 *    unordered_write, and unordered_access.
 *  - GENERAL -> GENERAL unsync barriers must emit on unsynchronized_cmdbuf
 *    rather than reordered_cmdbuf/cmdbuf, set has_unsync, leave ordered/reordered
 *    batch flags untouched, and never mutate ctx->need_barriers.
 *  - Repeated same-batch unsync barriers (both overlapping transfer writes and
 *    pre-sync shader reads) must succeed on unsynchronized_cmdbuf without tripping
 *    the usage_matches assertion.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "util/hash_table.h"
#include "util/set.h"

#include "zink_batch.h"
#include "zink_bo.h"
#include "zink_context.h"
#include "zink_resource.h"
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

struct barrier_record {
   unsigned calls;
   VkCommandBuffer last_cmdbuf;
   uint32_t last_image_barriers;
   uint32_t last_mem_barriers;
   VkAccessFlags2 last_dst_access;
   VkImageLayout last_old_layout;
   VkImageLayout last_new_layout;
};

static struct barrier_record g_rec;

static VKAPI_ATTR void VKAPI_CALL
mock_cmd_pipeline_barrier2(VkCommandBuffer commandBuffer,
                           const VkDependencyInfo *pDependencyInfo)
{
   g_rec.calls++;
   g_rec.last_cmdbuf = commandBuffer;
   g_rec.last_image_barriers = pDependencyInfo->imageMemoryBarrierCount;
   g_rec.last_mem_barriers = pDependencyInfo->memoryBarrierCount;
   if (pDependencyInfo->imageMemoryBarrierCount > 0) {
      g_rec.last_dst_access = pDependencyInfo->pImageMemoryBarriers[0].dstAccessMask;
      g_rec.last_old_layout = pDependencyInfo->pImageMemoryBarriers[0].oldLayout;
      g_rec.last_new_layout = pDependencyInfo->pImageMemoryBarriers[0].newLayout;
   } else if (pDependencyInfo->memoryBarrierCount > 0) {
      g_rec.last_dst_access = pDependencyInfo->pMemoryBarriers[0].dstAccessMask;
      g_rec.last_old_layout = VK_IMAGE_LAYOUT_UNDEFINED;
      g_rec.last_new_layout = VK_IMAGE_LAYOUT_UNDEFINED;
   }
}

int
main(void)
{
   struct zink_screen *screen = calloc(1, sizeof(*screen));
   struct zink_context *ctx = calloc(1, sizeof(*ctx));
   struct zink_batch_state *bs = calloc(1, sizeof(*bs));
   struct zink_resource *res = calloc(1, sizeof(*res));
   struct zink_resource_object *obj = calloc(1, sizeof(*obj));
   struct zink_bo *bo = calloc(1, sizeof(*bo));
   if (!screen || !ctx || !bs || !res || !obj || !bo) {
      fprintf(stderr, "OOM\n");
      return 1;
   }

   screen->info.have_KHR_synchronization2 = true;
   screen->info.have_KHR_unified_image_layouts = true;
   screen->driver_workarounds.general_layout = true;
   screen->gfx_queue = 0;
   screen->vk.CmdPipelineBarrier2 = mock_cmd_pipeline_barrier2;
   zink_synchronization_init(screen);

   ctx->base.screen = &screen->base;
   ctx->bs = bs;
   ctx->need_barriers[0] = _mesa_set_create(NULL, _mesa_hash_pointer, _mesa_key_pointer_equal);
   ctx->need_barriers[1] = _mesa_set_create(NULL, _mesa_hash_pointer, _mesa_key_pointer_equal);

   bs->cmdbuf = (VkCommandBuffer)(uintptr_t)0x1001;
   bs->reordered_cmdbuf = (VkCommandBuffer)(uintptr_t)0x2002;
   bs->unsynchronized_cmdbuf = (VkCommandBuffer)(uintptr_t)0x3003;
   bs->usage.submit_count = 2;
   bs->usage.usage = 2;

   bo->mem = (VkDeviceMemory)(uintptr_t)0x4004;
   obj->bo = bo;
   obj->image = (VkImage)(uintptr_t)0x5005;
   res->obj = obj;
   res->base.b.target = PIPE_TEXTURE_2D;
   res->aspect = VK_IMAGE_ASPECT_COLOR_BIT;
   res->queue = VK_QUEUE_FAMILY_IGNORED;
   res->bind_count[0] = 1; /* bound to gfx so deferring would touch need_barriers[0] */

   /* Case 1A: UNDEFINED -> GENERAL unsynchronized transition */
   memset(&g_rec, 0, sizeof(g_rec));
   res->layout = VK_IMAGE_LAYOUT_UNDEFINED;
   screen->image_barrier_unsync(ctx, res, VK_IMAGE_LAYOUT_GENERAL,
                                VK_ACCESS_TRANSFER_WRITE_BIT,
                                VK_PIPELINE_STAGE_TRANSFER_BIT);

   EXPECT(g_rec.calls == 1, "1A: expected 1 barrier call, got %u", g_rec.calls);
   EXPECT(g_rec.last_cmdbuf == bs->unsynchronized_cmdbuf,
          "1A: expected unsynchronized_cmdbuf (%p), got %p",
          (void *)bs->unsynchronized_cmdbuf, (void *)g_rec.last_cmdbuf);
   EXPECT(g_rec.last_image_barriers == 1,
          "1A: expected image barrier on layout transition, got %u",
          g_rec.last_image_barriers);
   EXPECT(bs->has_unsync, "1A: has_unsync must be true after UNDEFINED->GENERAL unsync barrier");
   EXPECT(!bs->has_reordered_work && !bs->has_work,
          "1A: must not touch ordered/reordered flags (reordered=%d work=%d)",
          bs->has_reordered_work, bs->has_work);
   EXPECT(obj->unordered_write && obj->unordered_read,
          "1A: unordered_write=%d unordered_read=%d must both be true",
          obj->unordered_write, obj->unordered_read);
   EXPECT(obj->unordered_access == VK_ACCESS_TRANSFER_WRITE_BIT,
          "1A: expected unordered_access=TRANSFER_WRITE (0x%x), got 0x%x",
          VK_ACCESS_TRANSFER_WRITE_BIT, obj->unordered_access);
   EXPECT(ctx->need_barriers[0]->entries == 0,
          "1A: unsync barrier must not add to ctx->need_barriers[0] (entries=%u)",
          ctx->need_barriers[0]->entries);

   /* Case 1B: Steady-state GENERAL -> GENERAL unsynchronized barrier after prior in-flight batch */
   struct zink_batch_usage prev_usage = { .usage = 1, .submit_count = 1 };
   memset(&g_rec, 0, sizeof(g_rec));
   res->layout = VK_IMAGE_LAYOUT_GENERAL;
   obj->access = VK_ACCESS_SHADER_WRITE_BIT;
   obj->access_stage = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
   obj->last_write = VK_ACCESS_SHADER_WRITE_BIT;
   obj->unordered_access = VK_ACCESS_NONE;
   obj->unordered_access_stage = VK_PIPELINE_STAGE_NONE;
   obj->unordered_write = false;
   obj->unordered_read = false;
   obj->has_ordered_access = true;
   bo->reads.u = NULL;
   bo->writes.u = &prev_usage;
   bo->writes.submit_count = prev_usage.submit_count;
   bs->has_unsync = false;
   bs->has_reordered_work = false;
   bs->has_work = false;
   _mesa_set_clear(ctx->need_barriers[0], NULL);

   screen->image_barrier_unsync(ctx, res, VK_IMAGE_LAYOUT_GENERAL,
                                VK_ACCESS_TRANSFER_WRITE_BIT,
                                VK_PIPELINE_STAGE_TRANSFER_BIT);

   EXPECT(g_rec.calls == 1, "1B: expected 1 barrier call, got %u", g_rec.calls);
   EXPECT(g_rec.last_cmdbuf == bs->unsynchronized_cmdbuf,
          "1B: expected unsynchronized_cmdbuf (%p), got %p (reordered=%p cmdbuf=%p)",
          (void *)bs->unsynchronized_cmdbuf, (void *)g_rec.last_cmdbuf,
          (void *)bs->reordered_cmdbuf, (void *)bs->cmdbuf);
   EXPECT(g_rec.last_mem_barriers == 1,
          "1B: expected memory barrier for GENERAL->GENERAL, got %u",
          g_rec.last_mem_barriers);
   EXPECT(bs->has_unsync, "1B: has_unsync must be true after GENERAL unsync barrier");
   EXPECT(!bs->has_reordered_work && !bs->has_work,
          "1B: must not touch reordered_cmdbuf/cmdbuf (has_reordered=%d has_work=%d)",
          bs->has_reordered_work, bs->has_work);
   EXPECT(obj->unordered_write && obj->unordered_read,
          "1B: unordered_write=%d unordered_read=%d must both be true",
          obj->unordered_write, obj->unordered_read);
   EXPECT(ctx->need_barriers[0]->entries == 0,
          "1B: unsync barrier must not add to ctx->need_barriers[0] (entries=%u)",
          ctx->need_barriers[0]->entries);

   /* Case 1C: Same-batch repeat unsynchronized write (overlapping transfer box) */
   bo->writes.u = &bs->usage;
   bo->writes.submit_count = bs->usage.submit_count;
   memset(&g_rec, 0, sizeof(g_rec));
   bs->has_unsync = false;
   bs->has_reordered_work = false;
   bs->has_work = false;
   _mesa_set_clear(ctx->need_barriers[0], NULL);

   screen->image_barrier_unsync(ctx, res, VK_IMAGE_LAYOUT_GENERAL,
                                VK_ACCESS_TRANSFER_WRITE_BIT,
                                VK_PIPELINE_STAGE_TRANSFER_BIT);

   EXPECT(g_rec.calls == 1, "1C: expected 1 barrier call, got %u", g_rec.calls);
   EXPECT(g_rec.last_cmdbuf == bs->unsynchronized_cmdbuf,
          "1C: expected unsynchronized_cmdbuf (%p), got %p",
          (void *)bs->unsynchronized_cmdbuf, (void *)g_rec.last_cmdbuf);
   EXPECT(bs->has_unsync && !bs->has_reordered_work && !bs->has_work,
          "1C: has_unsync=%d has_reordered=%d has_work=%d",
          bs->has_unsync, bs->has_reordered_work, bs->has_work);
   EXPECT(ctx->need_barriers[0]->entries == 0,
          "1C: unsync barrier must not add to ctx->need_barriers[0] (entries=%u)",
          ctx->need_barriers[0]->entries);

   /* Case 1D: Same-batch pre-sync shader read barrier (pre_sync_transfer_barrier) */
   memset(&g_rec, 0, sizeof(g_rec));
   bs->has_unsync = false;
   bs->has_reordered_work = false;
   bs->has_work = false;
   _mesa_set_clear(ctx->need_barriers[0], NULL);

   screen->image_barrier_unsync(ctx, res, VK_IMAGE_LAYOUT_GENERAL,
                                VK_ACCESS_SHADER_READ_BIT,
                                VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);

   EXPECT(g_rec.calls == 1, "1D: expected 1 barrier call, got %u", g_rec.calls);
   EXPECT(g_rec.last_cmdbuf == bs->unsynchronized_cmdbuf,
          "1D: expected unsynchronized_cmdbuf (%p), got %p",
          (void *)bs->unsynchronized_cmdbuf, (void *)g_rec.last_cmdbuf);
   EXPECT(bs->has_unsync && !bs->has_reordered_work && !bs->has_work,
          "1D: has_unsync=%d has_reordered=%d has_work=%d",
          bs->has_unsync, bs->has_reordered_work, bs->has_work);
   EXPECT(obj->unordered_write && obj->unordered_read,
          "1D: unordered_write=%d unordered_read=%d must stay true",
          obj->unordered_write, obj->unordered_read);
   EXPECT(ctx->need_barriers[0]->entries == 0,
          "1D: unsync barrier must not add to ctx->need_barriers[0] (entries=%u)",
          ctx->need_barriers[0]->entries);

   _mesa_set_destroy(ctx->need_barriers[0], NULL);
   _mesa_set_destroy(ctx->need_barriers[1], NULL);
   free(bo);
   free(obj);
   free(res);
   free(bs);
   free(ctx);
   free(screen);

   if (failures) {
      fprintf(stderr, "FAIL zink_sync_unsync_test: %u failure(s)\n", failures);
      return 1;
   }
   printf("PASS zink_sync_unsync_test\n");
   return 0;
}
