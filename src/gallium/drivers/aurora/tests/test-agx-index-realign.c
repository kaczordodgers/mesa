/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Native AGX3 chips fetch indices from a dword aligned address, so a U16 draw
 * that starts at an odd index gets a copy of its indices. glBufferSubData()
 * into an element buffer that an unfinished frame reads is a GPU copy. The
 * draw after it must not wait on the CPU for that frame.
 *
 * The no-op DRM shim finishes all work at once. Here, submitted work stays
 * busy until the driver waits for it.
 */
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <xf86drm.h>

#include "aurora/compiler/agx_compile.h"
#include "compiler/nir/nir_builder.h"
#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "util/driconf.h"
#include "util/u_inlines.h"
#include "util/u_threaded_context.h"
#include "util/xmlconfig.h"
#include "agx_public.h"
#include "agx_state.h"

#define CHECK(expr)                                                            \
   do {                                                                        \
      if (!(expr)) {                                                           \
         fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr);            \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

#define INDICES 2048

/* agx_state.c: AGX_MAX_GPU_INDEX_REALIGNS, AGX_GPU_INDEX_REALIGN_SKIPS */
#define MAX_COPIES 16
#define SKIPS      64

static bool gpu_busy;
static unsigned cpu_waits;

int
drmSyncobjWait(int fd, uint32_t *handles, unsigned count, int64_t timeout,
               unsigned flags, uint32_t *first)
{
   if (gpu_busy) {
      if (timeout <= 0) {
         errno = ETIME;
         return -ETIME;
      }
      cpu_waits++;
      gpu_busy = false;
   }
   if (first)
      *first = 0;
   return 0;
}

static void *
create_vs(struct pipe_context *pctx)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "index-realign VS");
   b.shader->info.io_lowered = true;

   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *in = nir_load_input(&b, 2, 32, zero, .base = 0,
                                .io_semantics.location = VERT_ATTRIB_GENERIC0,
                                .io_semantics.num_slots = 1);
   nir_def *pos =
      nir_vec4(&b, nir_channel(&b, in, 0), nir_channel(&b, in, 1),
               nir_imm_float(&b, 0.0f), nir_imm_float(&b, 1.0f));
   nir_store_output(&b, pos, zero, .base = 0, .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_POS);
   b.shader->info.inputs_read = VERT_BIT_GENERIC0;
   b.shader->info.outputs_written = VARYING_BIT_POS;
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));

   struct pipe_shader_state state = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = b.shader,
   };
   void *vs = pctx->create_vs_state(pctx, &state);
   CHECK(vs);
   return vs;
}

static void *
create_fs(struct pipe_context *pctx)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "index-realign FS");
   b.shader->info.io_lowered = true;
   nir_store_output(&b, nir_imm_vec4(&b, 0.25f, 0.5f, 0.75f, 1.0f),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_DATA0);
   b.shader->info.outputs_written = BITFIELD64_BIT(FRAG_RESULT_DATA0);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));

   struct pipe_shader_state state = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = b.shader,
   };
   void *fs = pctx->create_fs_state(pctx, &state);
   CHECK(fs);
   return fs;
}

/* The driver's context, with nothing left in the queue of the threaded one */
static struct agx_context *
driver(struct pipe_context *pipe)
{
   return agx_context(threaded_context_unwrap_sync(pipe));
}

static void
draw(struct pipe_context *pipe, struct pipe_resource *ib, unsigned start)
{
   const struct pipe_draw_info info = {
      .mode = MESA_PRIM_TRIANGLE_STRIP,
      .index_size = 2,
      .instance_count = 1,
      .max_index = ~0u,
      .index.resource = ib,
   };
   const struct pipe_draw_start_count_bias range = {.start = start, .count = 4};
   pipe->draw_vbo(pipe, &info, 0, NULL, &range, 1);
}

static void
upload(struct pipe_context *pipe, struct pipe_resource *ib)
{
   uint16_t indices[INDICES / 2];
   for (unsigned i = 0; i < ARRAY_SIZE(indices); ++i)
      indices[i] = i & 3;
   pipe->buffer_subdata(pipe, ib, PIPE_MAP_WRITE, 0, sizeof(indices), indices);
}

/* A frame reads the buffer and is still busy when the next one updates it. */
static struct agx_context *
update_in_flight(struct pipe_context *pipe, struct pipe_resource *ib)
{
   gpu_busy = false;
   agx_sync_all(driver(pipe), "test");

   gpu_busy = true;
   draw(pipe, ib, 0);
   pipe->flush(pipe, NULL, 0);
   struct agx_context *ctx = driver(pipe);
   CHECK(agx_any_batch_uses_resource(ctx, agx_resource(ib)));

   cpu_waits = 0;
   upload(pipe, ib);
   ctx = driver(pipe);
   CHECK(!cpu_waits);
   CHECK(agx_writer_get(ctx, agx_resource(ib)->bo->handle));
   return ctx;
}

/* Update the buffer in flight and draw count times from odd indices. Compare
 * the waits after the first draw and after all of them.
 */
static bool
odd_draws(struct pipe_context *pipe, struct pipe_resource *ib, unsigned count,
          unsigned first_waits, unsigned all_waits)
{
   update_in_flight(pipe, ib);
   draw(pipe, ib, 1);
   driver(pipe);
   const unsigned first = cpu_waits;

   for (unsigned i = 1; i < count; ++i)
      draw(pipe, ib, 4 * i + 1);
   struct agx_context *ctx = driver(pipe);
   CHECK(ctx->batch && ctx->batch->draws == count);

   if (first == first_waits && cpu_waits == all_waits)
      return true;

   fprintf(stderr,
           "%u odd draws after an update: %u waits at the first draw and %u in "
           "all, expected %u and %u\n",
           count, first, cpu_waits, first_waits, all_waits);
   return false;
}

int
main(void)
{
   int fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
   CHECK(fd >= 0);

   static const driOptionDescription options[] = {
#include "driinfo_asahi.h"
   };
   driOptionCache info, cache;
   driParseOptionInfo(&info, options, ARRAY_SIZE(options));
   struct pipe_screen_config config = {.options = &cache, .options_info = &info};
   struct pipe_screen *screen = agx_screen_create(fd, NULL, &config);
   CHECK(screen);
   const bool native = agx_chip_native_agx3(agx_device(screen)->chip);

   struct pipe_context *pipe =
      screen->context_create(screen, NULL, PIPE_CONTEXT_PREFER_THREADED);
   CHECK(pipe);
   CHECK(driver(pipe)->tc);

   const struct pipe_resource rt_templ = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = 128,
      .height0 = 64,
      .depth0 = 1,
      .array_size = 1,
      .bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW,
   };
   struct pipe_resource *rt = screen->resource_create(screen, &rt_templ);
   CHECK(rt);
   struct pipe_framebuffer_state fb = {
      .width = 128,
      .height = 64,
      .nr_cbufs = 1,
   };
   fb.cbufs[0].texture = rt;
   fb.cbufs[0].format = rt->format;
   pipe->set_framebuffer_state(pipe, &fb);

   const struct pipe_rasterizer_state rs_desc = {
      .fill_front = PIPE_POLYGON_MODE_FILL,
      .fill_back = PIPE_POLYGON_MODE_FILL,
      .depth_clip_near = true,
      .depth_clip_far = true,
   };
   const struct pipe_blend_state bl_desc = {
      .rt[0] = {.colormask = PIPE_MASK_RGBA},
   };
   const struct pipe_depth_stencil_alpha_state zs_desc = {0};
   const struct pipe_viewport_state vp = {
      .scale = {64.0f, 32.0f, 0.5f},
      .translate = {64.0f, 32.0f, 0.5f},
   };
   const struct pipe_vertex_element velem = {
      .src_format = PIPE_FORMAT_R32G32_FLOAT,
      .src_stride = 2 * sizeof(float),
   };
   static const float verts[8] = {-1, -1, 1, -1, -1, 1, 1, 1};
   struct pipe_resource *vb = pipe_buffer_create(
      screen, PIPE_BIND_VERTEX_BUFFER, PIPE_USAGE_DEFAULT, sizeof(verts));
   struct pipe_resource *ib = pipe_buffer_create(
      screen, PIPE_BIND_INDEX_BUFFER, PIPE_USAGE_DEFAULT, 2 * INDICES);
   CHECK(vb && ib);
   pipe_buffer_write(pipe, vb, 0, sizeof(verts), verts);
   uint16_t zero[INDICES] = {0};
   pipe_buffer_write(pipe, ib, 0, sizeof(zero), zero);

   void *rs = pipe->create_rasterizer_state(pipe, &rs_desc);
   void *bl = pipe->create_blend_state(pipe, &bl_desc);
   void *zs = pipe->create_depth_stencil_alpha_state(pipe, &zs_desc);
   void *ve = pipe->create_vertex_elements_state(pipe, 1, &velem);
   void *vs = create_vs(pipe);
   void *fs = create_fs(pipe);
   struct pipe_vertex_buffer vbuf = {0};
   pipe_resource_reference(&vbuf.buffer.resource, vb);
   pipe->set_vertex_buffers(pipe, 1, &vbuf);
   pipe->bind_rasterizer_state(pipe, rs);
   pipe->bind_blend_state(pipe, bl);
   pipe->bind_depth_stencil_alpha_state(pipe, zs);
   pipe->bind_vertex_elements_state(pipe, ve);
   pipe->bind_vs_state(pipe, vs);
   pipe->bind_fs_state(pipe, fs);
   pipe->set_viewport_states(pipe, 0, 1, &vp);
   pipe->set_sample_mask(pipe, 0xf);

   /* An even start reads the buffer itself. */
   struct agx_context *ctx = update_in_flight(pipe, ib);
   draw(pipe, ib, 2);
   ctx = driver(pipe);
   CHECK(!cpu_waits);
   CHECK(ctx->batch && ctx->batch->draws == 1);
   CHECK(agx_batch_uses_bo(ctx->batch, agx_resource(ib)->bo));

   /* An odd start reads a copy, made on the GPU after the update. */
   ctx = update_in_flight(pipe, ib);
   draw(pipe, ib, 1);
   ctx = driver(pipe);
   if (cpu_waits) {
      fprintf(stderr, "a draw at an odd index waited %u times for the GPU\n",
              cpu_waits);
      return 1;
   }
   CHECK(ctx->batch && ctx->batch->draws == 1);
   CHECK(agx_batch_uses_bo(ctx->batch, agx_resource(ib)->bo) == !native);
   /* The vertex stage waits for the copy */
   CHECK(ctx->batch->vtx_needs_compute_barrier);

   /* Up to the limit no update waits. */
   unsigned failures = 0;
   for (unsigned u = 0; u < 3; ++u)
      failures += !odd_draws(pipe, ib, MAX_COPIES, 0, 0);

   /* Above it, the first update makes the copies and then waits. The next ones
    * wait at their first draw, without copies. After them the GPU gets another
    * try, and an update with few draws does not wait.
    */
   static const unsigned above[] = {MAX_COPIES + 1, 40};
   for (unsigned i = 0; i < ARRAY_SIZE(above); ++i) {
      failures += !odd_draws(pipe, ib, above[i], 0, native);
      for (unsigned u = 0; u < SKIPS; ++u) {
         if (!odd_draws(pipe, ib, above[i], native, native)) {
            failures++;
            break;
         }
      }
      failures += !odd_draws(pipe, ib, 1, 0, 0);
   }
   if (failures)
      return 1;

   /* Without a writer, the CPU reads the indices as before. */
   ctx = driver(pipe);
   gpu_busy = false;
   agx_sync_all(ctx, "test");
   gpu_busy = true;
   cpu_waits = 0;
   draw(pipe, ib, 1);
   ctx = driver(pipe);
   CHECK(!cpu_waits);
   CHECK(ctx->batch && ctx->batch->draws == 1);
   CHECK(!ctx->batch->vtx_needs_compute_barrier);

   gpu_busy = false;
   agx_sync_all(ctx, "test");
   pipe->set_vertex_buffers(pipe, 0, NULL);
   pipe->bind_vs_state(pipe, NULL);
   pipe->bind_fs_state(pipe, NULL);
   pipe->bind_vertex_elements_state(pipe, NULL);
   pipe->bind_rasterizer_state(pipe, NULL);
   pipe->bind_blend_state(pipe, NULL);
   pipe->bind_depth_stencil_alpha_state(pipe, NULL);
   pipe->delete_vs_state(pipe, vs);
   pipe->delete_fs_state(pipe, fs);
   pipe->delete_vertex_elements_state(pipe, ve);
   pipe->delete_rasterizer_state(pipe, rs);
   pipe->delete_blend_state(pipe, bl);
   pipe->delete_depth_stencil_alpha_state(pipe, zs);
   pipe_resource_reference(&vb, NULL);
   pipe_resource_reference(&ib, NULL);
   pipe_resource_reference(&rt, NULL);
   pipe->destroy(pipe);
   screen->destroy(screen);
   driDestroyOptionInfo(&info);
   close(fd);
   printf("index-realign: ok\n");
   return 0;
}
