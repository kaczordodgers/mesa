/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* With a geometry shader, the driver takes a draw with primitive restart apart
 * on the GPU, and uploads the draw's arguments for that. Each draw has to give
 * its reference to the upload buffer back, or no upload buffer that such a draw
 * used is ever freed. Runs under the no-op DRM shim.
 */
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "util/driconf.h"
#include "util/u_inlines.h"
#include "util/u_upload_mgr.h"
#include "util/xmlconfig.h"
#include "agx_public.h"
#include "agx_state.h"

#define DRAWS 8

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
create_gs(struct pipe_context *pctx)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_GEOMETRY,
                                                  &agx_nir_options, "gs");
   b.shader->info.gs.input_primitive = MESA_PRIM_TRIANGLES;
   b.shader->info.gs.output_primitive = MESA_PRIM_TRIANGLE_STRIP;
   b.shader->info.gs.vertices_in = 3;
   b.shader->info.gs.vertices_out = 3;
   b.shader->info.gs.invocations = 1;
   b.shader->info.gs.active_stream_mask = 1;

   nir_variable *in =
      nir_variable_create(b.shader, nir_var_shader_in,
                          glsl_array_type(glsl_vec4_type(), 3, 0), "in");
   in->data.location = VARYING_SLOT_VAR0;
   nir_variable *pos = nir_create_variable_with_location(
      b.shader, nir_var_shader_out, VARYING_SLOT_POS, glsl_vec4_type());
   nir_variable *var = nir_create_variable_with_location(
      b.shader, nir_var_shader_out, VARYING_SLOT_VAR0, glsl_vec4_type());

   for (unsigned v = 0; v < 3; ++v) {
      nir_def *value = nir_load_array_var_imm(&b, in, v);
      nir_store_var(&b, pos, value, 0xf);
      nir_store_var(&b, var, value, 0xf);
      nir_emit_vertex(&b, .stream_id = 0);
   }
   nir_end_primitive(&b, .stream_id = 0);
   struct pipe_shader_state state = finish(&b);
   return pctx->create_gs_state(pctx, &state);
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

int
main(void)
{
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

   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);

   const struct pipe_resource templ = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = 64,
      .height0 = 64,
      .depth0 = 1,
      .array_size = 1,
      .bind = PIPE_BIND_RENDER_TARGET,
   };
   const uint32_t index_data[6] = {0, 1, 2, ~0u, 3, 4};
   struct pipe_resource *rt = screen->resource_create(screen, &templ);
   struct pipe_resource *indices = pipe_buffer_create(
      screen, PIPE_BIND_INDEX_BUFFER, PIPE_USAGE_DEFAULT, sizeof(index_data));
   CHECK(rt && indices);
   memcpy(agx_bo_map(agx_resource(indices)->bo), index_data,
          sizeof(index_data));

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
   void *vs = create_vs(pctx), *gs = create_gs(pctx), *fs = create_fs(pctx);
   CHECK(cso_rast && cso_blend && cso_depth && cso_ve && vs && gs && fs);

   pctx->bind_rasterizer_state(pctx, cso_rast);
   pctx->bind_blend_state(pctx, cso_blend);
   pctx->bind_depth_stencil_alpha_state(pctx, cso_depth);
   pctx->bind_vertex_elements_state(pctx, cso_ve);
   pctx->set_framebuffer_state(pctx, &fb);
   pctx->set_viewport_states(pctx, 0, 1, &vp);
   pctx->set_sample_mask(pctx, ~0u);
   pctx->bind_vs_state(pctx, vs);
   pctx->bind_gs_state(pctx, gs);
   pctx->bind_fs_state(pctx, fs);

   /* Hold the buffer that the draws' arguments go to */
   struct pipe_resource *upload = NULL;
   unsigned offset = 0;
   void *map = NULL;
   u_upload_alloc_ref(pctx->const_uploader, 0, 4, 4, &offset, &upload, &map);
   CHECK(upload);

   const struct pipe_draw_info draw_info = {
      .mode = MESA_PRIM_TRIANGLE_STRIP,
      .index_size = 4,
      .index.resource = indices,
      .primitive_restart = true,
      .restart_index = ~0u,
      .instance_count = 1,
   };
   const struct pipe_draw_start_count_bias draw = {.count = 6};
   for (unsigned i = 0; i < DRAWS; ++i) {
      pctx->draw_vbo(pctx, &draw_info, 0, NULL, &draw, 1);
      CHECK(agx_context(pctx)->batch && agx_context(pctx)->batch->draws);
      pctx->flush(pctx, NULL, 0);
   }

   pctx->bind_vs_state(pctx, NULL);
   pctx->bind_gs_state(pctx, NULL);
   pctx->bind_fs_state(pctx, NULL);
   pctx->delete_vs_state(pctx, vs);
   pctx->delete_gs_state(pctx, gs);
   pctx->delete_fs_state(pctx, fs);
   pctx->delete_rasterizer_state(pctx, cso_rast);
   pctx->delete_blend_state(pctx, cso_blend);
   pctx->delete_depth_stencil_alpha_state(pctx, cso_depth);
   pctx->delete_vertex_elements_state(pctx, cso_ve);
   pctx->destroy(pctx);

   /* Without the context, only this test holds it. */
   const int leaked = p_atomic_read(&upload->reference.count) - 1;
   printf("%u draws left %d references to the upload buffer\n", DRAWS, leaked);

   pipe_resource_reference(&upload, NULL);
   pipe_resource_reference(&indices, NULL);
   pipe_resource_reference(&rt, NULL);
   screen->destroy(screen);
   glsl_type_singleton_decref();
   return leaked != 0;
}
