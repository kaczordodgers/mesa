/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* When the command stream of a render outgrows its buffer, the driver goes on in
 * another one and links the two. The command processor of M5 and M6 adds the
 * render context's base to the target of that link, so the link has to hold an
 * offset from it. Runs under the no-op DRM shim.
 */
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "util/driconf.h"
#include "util/u_inlines.h"
#include "util/xmlconfig.h"
#include "agx_public.h"
#include "agx_state.h"
#include "aurora/lib/agx3c_va.h"
#include "aurora/lib/agx_vdm_stream_link_core.h"

#define CHECK(expr) do { \
   if (!(expr)) { \
      fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr); \
      exit(1); \
   } \
} while (0)

static void
store_output(nir_builder *b, gl_varying_slot slot, nir_def *value)
{
   nir_variable *var = nir_create_variable_with_location(
      b->shader, nir_var_shader_out, slot, glsl_vec4_type());
   nir_store_var(b, var, value, 0xf);
}

static struct pipe_shader_state
finish(nir_builder *b)
{
   nir_shader_gather_info(b->shader, b->impl);
   return (struct pipe_shader_state){
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = b->shader,
   };
}

static void *
create_vs(struct pipe_context *pctx)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
                                                  &agx_nir_options, "vs");
   nir_def *x = nir_u2f32(&b, nir_load_vertex_id(&b));
   store_output(&b, VARYING_SLOT_POS,
                nir_vec4(&b, x, x, nir_imm_float(&b, 0), nir_imm_float(&b, 1)));
   store_output(&b, VARYING_SLOT_VAR0, nir_replicate(&b, x, 4));
   struct pipe_shader_state state = finish(&b);
   return pctx->create_vs_state(pctx, &state);
}

static void *
create_fs(struct pipe_context *pctx)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options, "fs");
   nir_variable *in = nir_create_variable_with_location(
      b.shader, nir_var_shader_in, VARYING_SLOT_VAR0, glsl_vec4_type());
   nir_variable *out = nir_create_variable_with_location(
      b.shader, nir_var_shader_out, FRAG_RESULT_DATA0, glsl_vec4_type());
   nir_store_var(&b, out, nir_load_var(&b, in), 0xf);
   struct pipe_shader_state state = finish(&b);
   return pctx->create_fs_state(pctx, &state);
}

/* The address the GPU has for a pointer into the pool */
static uint64_t
pool_address(struct agx_pool *pool, const uint8_t *cpu)
{
   util_dynarray_foreach(&pool->bos, struct agx_bo *, bo) {
      const uint8_t *map = agx_bo_map(*bo);
      if (cpu >= map && cpu < map + (*bo)->size)
         return (*bo)->va->addr + (cpu - map);
   }

   return 0;
}

int
main(void)
{
   setvbuf(stdout, NULL, _IOLBF, 0);
   glsl_type_singleton_init_or_ref();
   int fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
   CHECK(fd >= 0);
   static const driOptionDescription descriptions[] = {
#include "driinfo_asahi.h"
   };
   driOptionCache info, options;
   driParseOptionInfo(&info, descriptions, ARRAY_SIZE(descriptions));
   const struct pipe_screen_config config = {
      .options = &options,
      .options_info = &info,
   };
   struct pipe_screen *screen = agx_screen_create(fd, NULL, &config);
   CHECK(screen);

   const struct pipe_resource templ = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = 64,
      .height0 = 64,
      .depth0 = 1,
      .array_size = 1,
      .bind = PIPE_BIND_RENDER_TARGET,
   };
   struct pipe_resource *rt = screen->resource_create(screen, &templ);
   CHECK(rt);
   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);

   const struct pipe_rasterizer_state rast = {
      .depth_clip_near = true,
      .depth_clip_far = true,
      .point_size = 1,
      .line_width = 1,
   };
   const struct pipe_blend_state blend = {.max_rt = 0, .rt[0].colormask = 0xf};
   const struct pipe_depth_stencil_alpha_state depth = {0};
   const struct pipe_viewport_state vp = {
      .scale = {32, 32, 0.5},
      .translate = {32, 32, 0.5},
   };
   const struct pipe_framebuffer_state fb = {
      .width = 64,
      .height = 64,
      .layers = 1,
      .nr_cbufs = 1,
      .cbufs[0] = {.texture = rt, .format = rt->format},
   };
   void *cso_rast = pctx->create_rasterizer_state(pctx, &rast);
   void *cso_blend = pctx->create_blend_state(pctx, &blend);
   void *cso_depth = pctx->create_depth_stencil_alpha_state(pctx, &depth);
   void *cso_ve = pctx->create_vertex_elements_state(pctx, 0, NULL);
   void *vs = create_vs(pctx), *fs = create_fs(pctx);
   CHECK(cso_rast && cso_blend && cso_depth && cso_ve && vs && fs);

   pctx->bind_rasterizer_state(pctx, cso_rast);
   pctx->bind_blend_state(pctx, cso_blend);
   pctx->bind_depth_stencil_alpha_state(pctx, cso_depth);
   pctx->bind_vertex_elements_state(pctx, cso_ve);
   pctx->set_framebuffer_state(pctx, &fb);
   pctx->set_viewport_states(pctx, 0, 1, &vp);
   pctx->set_sample_mask(pctx, ~0u);
   pctx->bind_vs_state(pctx, vs);
   pctx->bind_fs_state(pctx, fs);

   const struct pipe_draw_info draw_info = {
      .mode = MESA_PRIM_TRIANGLES,
      .instance_count = 1,
   };
   const struct pipe_draw_start_count_bias draw = {.count = 3};
   pctx->draw_vbo(pctx, &draw_info, 0, NULL, &draw, 1);

   struct agx_batch *batch = ctx->batch;
   CHECK(batch && batch->vdm.bo && batch->draws);
   const uint8_t *first = agx_bo_map(batch->vdm.bo);
   const uint8_t *first_end = first + batch->vdm.bo->size;
   const uint8_t *link = NULL;
   unsigned draws = 1;

   /* The link goes to where the stream stood before the draw that did not fit */
   while (batch->vdm.current >= first && batch->vdm.current < first_end) {
      CHECK(draws < 100000);
      link = batch->vdm.current;
      pctx->draw_vbo(pctx, &draw_info, 0, NULL, &draw, 1);
      CHECK(ctx->batch == batch && !agx_batch_alloc_failed(batch));
      draws++;
   }

   /* The new buffer is 64 KiB */
   const uint64_t next = pool_address(&batch->pool, batch->vdm.end - 65536);
   uint64_t target = 0;
   CHECK(next >= AGX_M5_DRIVER_BASE);
   CHECK(link && agx_vdm_stream_link_core_unpack(
                    agx_device(screen)->chip, link,
                    AGX_VDM_STREAM_LINK_CORE_LENGTH, &target));
   printf("draw %u: new buffer at 0x%llx, the GPU goes to 0x%llx\n", draws,
          (unsigned long long)next,
          (unsigned long long)(AGX_M5_DRIVER_BASE + target));
   CHECK(AGX_M5_DRIVER_BASE + target == next);

   pctx->flush(pctx, NULL, 0);
   pctx->bind_vs_state(pctx, NULL);
   pctx->bind_fs_state(pctx, NULL);
   pctx->delete_vs_state(pctx, vs);
   pctx->delete_fs_state(pctx, fs);
   pctx->delete_rasterizer_state(pctx, cso_rast);
   pctx->delete_blend_state(pctx, cso_blend);
   pctx->delete_depth_stencil_alpha_state(pctx, cso_depth);
   pctx->delete_vertex_elements_state(pctx, cso_ve);
   pctx->destroy(pctx);
   pipe_resource_reference(&rt, NULL);
   screen->destroy(screen);
   glsl_type_singleton_decref();
   return 0;
}
