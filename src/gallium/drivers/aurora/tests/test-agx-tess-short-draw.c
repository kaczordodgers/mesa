/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Without a tessellation control shader, the driver binds one of its own for the
 * time of the draw. It belongs to the vertex shader and is freed with it, so no
 * draw may leave it bound: not one with too few vertices for a patch either.
 * Runs under the no-op DRM shim.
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
create_tes(struct pipe_context *pctx)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_TESS_EVAL,
                                                  &agx_nir_options, "tes");
   b.shader->info.tess._primitive_mode = TESS_PRIMITIVE_TRIANGLES;
   b.shader->info.tess.spacing = TESS_SPACING_EQUAL;
   nir_def *coord = nir_load_tess_coord(&b);
   nir_def *pos =
      nir_vec4(&b, nir_channel(&b, coord, 0), nir_channel(&b, coord, 1),
               nir_imm_float(&b, 0), nir_imm_float(&b, 1));
   store_output(&b, VARYING_SLOT_POS, pos);
   store_output(&b, VARYING_SLOT_VAR0, pos);
   struct pipe_shader_state state = finish(&b);
   return pctx->create_tes_state(pctx, &state);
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

static void
draw_patches(struct pipe_context *pctx, unsigned count)
{
   const struct pipe_draw_info info = {
      .mode = MESA_PRIM_PATCHES,
      .instance_count = 1,
   };
   const struct pipe_draw_start_count_bias draw = {.count = count};
   pctx->draw_vbo(pctx, &info, 0, NULL, &draw, 1);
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
   void *vs = create_vs(pctx), *other_vs = create_vs(pctx);
   void *tes = create_tes(pctx), *fs = create_fs(pctx);
   CHECK(cso_rast && cso_blend && cso_depth && cso_ve);
   CHECK(vs && other_vs && tes && fs);

   pctx->bind_rasterizer_state(pctx, cso_rast);
   pctx->bind_blend_state(pctx, cso_blend);
   pctx->bind_depth_stencil_alpha_state(pctx, cso_depth);
   pctx->bind_vertex_elements_state(pctx, cso_ve);
   pctx->set_framebuffer_state(pctx, &fb);
   pctx->set_viewport_states(pctx, 0, 1, &vp);
   pctx->set_sample_mask(pctx, ~0u);
   pctx->set_tess_state(pctx, (float[]){2, 2, 2, 2}, (float[]){2, 2});
   pctx->bind_vs_state(pctx, vs);
   pctx->bind_tes_state(pctx, tes);
   pctx->bind_fs_state(pctx, fs);

   /* Three vertices are no patch of four, so this draws nothing. */
   pctx->set_patch_vertices(pctx, 4);
   draw_patches(pctx, 3);
   printf("control shader after the empty draw: %s\n",
          ctx->stage[MESA_SHADER_TESS_CTRL].shader ? "still bound" : "none");

   /* Now the program goes, and another one draws. The state tracker knows of no
    * control shader and unbinds none. */
   pctx->bind_vs_state(pctx, other_vs);
   pctx->delete_vs_state(pctx, vs);
   pctx->set_patch_vertices(pctx, 3);
   draw_patches(pctx, 3);
   CHECK(!ctx->stage[MESA_SHADER_TESS_CTRL].shader);
   CHECK(ctx->batch && ctx->batch->draws);

   pctx->flush(pctx, NULL, 0);
   pctx->bind_vs_state(pctx, NULL);
   pctx->bind_tes_state(pctx, NULL);
   pctx->bind_fs_state(pctx, NULL);
   pctx->delete_vs_state(pctx, other_vs);
   pctx->delete_tes_state(pctx, tes);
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
