/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * A blended draw on native AGX3 compiles its fragment main and colour epilog
 * as one program (agx_compile_inline_blend_fs()). Check under the no-op DRM
 * shim that a second screen, as a second start of a program, takes that
 * program from the disk cache, that it is the same one, and that a damaged
 * cache entry is compiled again.
 */
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "aurora/compiler/agx_compile.h"
#include "compiler/nir/nir_builder.h"
#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "util/disk_cache.h"
#include "util/driconf.h"
#include "util/hash_table.h"
#include "util/u_inlines.h"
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

/* In-memory backing store for the disk cache */
static struct {
   cache_key key;
   void *data;
   signed long size;
} entries[32];
static unsigned nr_entries, nr_hits, nr_misses;

/* Shader variants of the last draw */
static unsigned nr_variants, nr_pre_draw_extra;

static void
mem_put(const void *key, signed long key_size, const void *value,
        signed long size)
{
   CHECK(key_size == CACHE_KEY_SIZE && nr_entries < ARRAY_SIZE(entries));
   memcpy(entries[nr_entries].key, key, CACHE_KEY_SIZE);
   entries[nr_entries].data = malloc(size);
   CHECK(entries[nr_entries].data);
   memcpy(entries[nr_entries].data, value, size);
   entries[nr_entries++].size = size;
}

static signed long
mem_get(const void *key, signed long key_size, void *value, signed long size)
{
   for (unsigned i = 0; i < nr_entries; ++i) {
      if (memcmp(entries[i].key, key, CACHE_KEY_SIZE))
         continue;
      if (size < entries[i].size)
         return 0;
      memcpy(value, entries[i].data, entries[i].size);
      nr_hits++;
      return entries[i].size;
   }
   nr_misses++;
   return 0;
}

static void *
create_shader(struct pipe_context *pipe, mesa_shader_stage stage, unsigned ubo)
{
   nir_builder b = nir_builder_init_simple_shader(stage, &agx_nir_options,
                                                  "inline blend disk cache");
   b.shader->info.internal = false;
   if (stage == MESA_SHADER_VERTEX) {
      nir_store_output(&b, nir_imm_vec4(&b, 0, 0, 0, 1), nir_imm_int(&b, 0),
                       .write_mask = 0xf,
                       .io_semantics.location = VARYING_SLOT_POS);
   } else {
      nir_def *pos = nir_fmul_imm(&b, nir_load_frag_coord(&b), 1.0 / 64.0);
      nir_def *color =
         nir_load_ubo(&b, 4, 32, nir_imm_int(&b, ubo), nir_imm_int(&b, 0),
                      .align_mul = 16, .range = 16);
      b.shader->info.num_ubos = ubo + 1;
      nir_store_output(&b, nir_fmul(&b, pos, color), nir_imm_int(&b, 0),
                       .write_mask = 0xf, .src_type = nir_type_float32,
                       .io_semantics.location = FRAG_RESULT_DATA0);
   }
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));

   struct pipe_shader_state state = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = b.shader,
   };
   void *cso = stage == MESA_SHADER_VERTEX
                  ? pipe->create_vs_state(pipe, &state)
                  : pipe->create_fs_state(pipe, &state);
   CHECK(cso);
   return cso;
}

/* Start the driver, draw one blended triangle and return a copy of the inline
 * blend program that the draw launched. */
static void *
blended_draw(const struct pipe_screen_config *config, unsigned ubo,
             size_t *size)
{
   int fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
   CHECK(fd >= 0);
   struct pipe_screen *screen = agx_screen_create(fd, NULL, config);
   CHECK(screen);

   if (agx_screen(screen)->disk_cache)
      disk_cache_destroy(agx_screen(screen)->disk_cache);
   struct disk_cache *cache = disk_cache_create("asahi-test", "0", 0);
   CHECK(cache);
   disk_cache_set_callbacks(cache, mem_put, mem_get);
   agx_screen(screen)->disk_cache = cache;

   struct pipe_context *pipe = screen->context_create(screen, NULL, 0);
   CHECK(pipe);
   struct agx_context *ctx = agx_context(pipe);

   struct pipe_resource tmpl = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = 64,
      .height0 = 64,
      .depth0 = 1,
      .array_size = 1,
      .bind = PIPE_BIND_RENDER_TARGET,
   };
   struct pipe_resource *color = screen->resource_create(screen, &tmpl);
   CHECK(color);
   struct pipe_framebuffer_state fb = {
      .width = 64,
      .height = 64,
      .nr_cbufs = 1,
   };
   fb.cbufs[0].texture = color;
   fb.cbufs[0].format = color->format;
   pipe->set_framebuffer_state(pipe, &fb);

   struct pipe_viewport_state vp = {
      .scale = {32, 32, 0.5f},
      .translate = {32, 32, 0.5f},
   };
   pipe->set_viewport_states(pipe, 0, 1, &vp);

   struct pipe_blend_state blend = {0};
   blend.rt[0].blend_enable = true;
   blend.rt[0].colormask = PIPE_MASK_RGBA;
   blend.rt[0].rgb_func = blend.rt[0].alpha_func = PIPE_BLEND_ADD;
   blend.rt[0].rgb_src_factor = PIPE_BLENDFACTOR_ONE;
   blend.rt[0].alpha_src_factor = PIPE_BLENDFACTOR_ONE;
   blend.rt[0].rgb_dst_factor = PIPE_BLENDFACTOR_INV_SRC_ALPHA;
   blend.rt[0].alpha_dst_factor = PIPE_BLENDFACTOR_INV_SRC_ALPHA;
   void *blend_cso = pipe->create_blend_state(pipe, &blend);
   pipe->bind_blend_state(pipe, blend_cso);

   struct pipe_depth_stencil_alpha_state dsa = {0};
   void *dsa_cso = pipe->create_depth_stencil_alpha_state(pipe, &dsa);
   pipe->bind_depth_stencil_alpha_state(pipe, dsa_cso);
   struct pipe_rasterizer_state rs = {
      .depth_clip_near = true,
      .depth_clip_far = true,
   };
   void *rs_cso = pipe->create_rasterizer_state(pipe, &rs);
   pipe->bind_rasterizer_state(pipe, rs_cso);
   void *elements = pipe->create_vertex_elements_state(pipe, 0, NULL);
   pipe->bind_vertex_elements_state(pipe, elements);
   void *vs = create_shader(pipe, MESA_SHADER_VERTEX, 0);
   void *fs = create_shader(pipe, MESA_SHADER_FRAGMENT, ubo);
   pipe->bind_vs_state(pipe, vs);
   pipe->bind_fs_state(pipe, fs);
   struct agx_uncompiled_shader *vs_so = vs, *fs_so = fs;
   util_queue_fence_wait(&vs_so->ready);
   util_queue_fence_wait(&fs_so->ready);
   disk_cache_wait_for_idle(cache);
   const unsigned pre_variants =
      _mesa_hash_table_num_entries(vs_so->variants) +
      _mesa_hash_table_num_entries(fs_so->variants);
   nr_pre_draw_extra = nr_entries > pre_variants ? nr_entries - pre_variants : 0;

   static const float color_data[4] = {1, 1, 1, 0.5f};
   const struct pipe_constant_buffer cb = {
      .buffer_size = sizeof(color_data),
      .user_buffer = color_data,
   };
   pipe->set_constant_buffer(pipe, MESA_SHADER_FRAGMENT, ubo, &cb);

   struct pipe_draw_info info = {
      .mode = MESA_PRIM_TRIANGLES,
      .instance_count = 1,
   };
   struct pipe_draw_start_count_bias range = {.count = 3};
   pipe->draw_vbo(pipe, &info, 0, NULL, &range, 1);

   const struct agx_linked_shader *linked = ctx->linked.fs;
   CHECK(linked && linked->inline_blend_fs);
   const struct agx_compiled_shader *inline_fs = linked->inline_blend_fs;
   CHECK(inline_fs->bo && inline_fs->b.info.binary_size);
   CHECK(inline_fs->push_range_count &&
         inline_fs->push_range_count == ctx->fs->push_range_count);
   CHECK(!memcmp(inline_fs->push, ctx->fs->push,
                 sizeof(inline_fs->push[0]) * inline_fs->push_range_count));
   *size = inline_fs->b.info.binary_size;
   void *binary = malloc(*size);
   CHECK(binary);
   memcpy(binary, inline_fs->b.binary, *size);
   CHECK(!memcmp(agx_bo_map(inline_fs->bo), binary, *size));

   nr_variants = _mesa_hash_table_num_entries(vs_so->variants) +
                 _mesa_hash_table_num_entries(fs_so->variants);

   pipe->flush(pipe, NULL, 0);
   disk_cache_wait_for_idle(cache);

   pipe->bind_vs_state(pipe, NULL);
   pipe->delete_vs_state(pipe, vs);
   pipe->bind_fs_state(pipe, NULL);
   pipe->delete_fs_state(pipe, fs);
   pipe->bind_blend_state(pipe, NULL);
   pipe->delete_blend_state(pipe, blend_cso);
   pipe->bind_depth_stencil_alpha_state(pipe, NULL);
   pipe->delete_depth_stencil_alpha_state(pipe, dsa_cso);
   pipe->bind_rasterizer_state(pipe, NULL);
   pipe->delete_rasterizer_state(pipe, rs_cso);
   pipe->bind_vertex_elements_state(pipe, NULL);
   pipe->delete_vertex_elements_state(pipe, elements);
   pipe_resource_reference(&color, NULL);
   pipe->destroy(pipe);
   screen->destroy(screen);
   close(fd);
   return binary;
}

int
main(void)
{
   static const driOptionDescription descriptions[] = {
#include "driinfo_asahi.h"
   };
   driOptionCache dinfo = {0}, doptions = {0};
   driParseOptionInfo(&dinfo, descriptions, ARRAY_SIZE(descriptions));
   const struct pipe_screen_config config = {
      .options = &doptions,
      .options_info = &dinfo,
   };

   size_t first_size, second_size;
   void *first = blended_draw(&config, 0, &first_size);
   const unsigned stored = nr_entries;
   printf("first start: %u shader variants, %u programs stored\n", nr_variants,
          stored);

   /* The inline blend program is stored next to the shader variants. */
   CHECK(stored == nr_pre_draw_extra + nr_variants + 1);

   nr_hits = nr_misses = 0;
   void *second = blended_draw(&config, 0, &second_size);
   printf("second start: %u from the cache, %u missing, %u stored\n", nr_hits,
          nr_misses, nr_entries - stored);

   CHECK(nr_hits == stored && nr_misses == 0 && nr_entries == stored);
   CHECK(first_size == second_size && !memcmp(first, second, first_size));

   free(second);

   /* The same shader with its colour in another buffer needs its own push
    * ranges, which blended_draw() checks. */
   free(blended_draw(&config, 1, &second_size));

   /* Damage every entry: all of them must be compiled again. */
   for (unsigned i = 0; i < nr_entries; ++i)
      entries[i].size /= 2;
   second = blended_draw(&config, 0, &second_size);
   CHECK(first_size == second_size && !memcmp(first, second, first_size));

   free(first);
   free(second);
   for (unsigned i = 0; i < nr_entries; ++i)
      free(entries[i].data);
   driDestroyOptionCache(&dinfo);
   return 0;
}
