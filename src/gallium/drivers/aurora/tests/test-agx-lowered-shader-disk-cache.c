/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * agx_shader_initialize() lowers and optimizes a shader before its variants
 * can be looked up in the disk cache. Check under the no-op DRM shim that a
 * second screen, as a second start of a program, takes the lowered shader from
 * the disk cache, that it is the same one, that the context options it depends
 * on are part of its key, and that a damaged entry is lowered again.
 */
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "aurora/compiler/agx_compile.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_xfb_info.h"
#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "util/compress.h"
#include "util/disk_cache.h"
#include "util/driconf.h"
#include "util/hash_table.h"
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
} entries[64];
static unsigned nr_entries, nr_hits, nr_misses;
static simple_mtx_t entries_lock = SIMPLE_MTX_INITIALIZER;

static void
mem_put(const void *key, signed long key_size, const void *value,
        signed long size)
{
   simple_mtx_lock(&entries_lock);
   CHECK(key_size == CACHE_KEY_SIZE && nr_entries < ARRAY_SIZE(entries));
   memcpy(entries[nr_entries].key, key, CACHE_KEY_SIZE);
   entries[nr_entries].data = malloc(size);
   CHECK(entries[nr_entries].data);
   memcpy(entries[nr_entries].data, value, size);
   entries[nr_entries++].size = size;
   simple_mtx_unlock(&entries_lock);
}

static signed long
mem_get(const void *key, signed long key_size, void *value, signed long size)
{
   signed long found = 0;
   simple_mtx_lock(&entries_lock);
   for (unsigned i = 0; i < nr_entries && !found; ++i) {
      if (!memcmp(entries[i].key, key, CACHE_KEY_SIZE) &&
          size >= entries[i].size) {
         memcpy(value, entries[i].data, entries[i].size);
         found = entries[i].size;
      }
   }
   if (found)
      nr_hits++;
   else
      nr_misses++;
   simple_mtx_unlock(&entries_lock);
   return found;
}

static nir_shader *
build_shader(mesa_shader_stage stage)
{
   nir_builder b = nir_builder_init_simple_shader(stage, &agx_nir_options,
                                                  "lowered shader disk cache");
   b.shader->info.internal = false;
   nir_def *zero = nir_imm_int(&b, 0);

   if (stage == MESA_SHADER_VERTEX) {
      /* A position that the driver can evaluate itself (fsq_pos) */
      nir_def *in = nir_load_input(
         &b, 4, 32, zero, .dest_type = nir_type_float32,
         .io_semantics.location = VERT_ATTRIB_GENERIC0,
         .io_semantics.num_slots = 1);
      nir_store_output(&b, nir_fmul_imm(&b, in, 2.0), zero, .write_mask = 0xf,
                       .src_type = nir_type_float32,
                       .io_semantics.location = VARYING_SLOT_POS,
                       .io_semantics.num_slots = 1);

      b.shader->xfb_info = rzalloc_size(b.shader, nir_xfb_info_size(1));
      b.shader->xfb_info->buffers_written = 1;
      b.shader->xfb_info->streams_written = 1;
      b.shader->xfb_info->buffers[0].stride = 16;
      b.shader->xfb_info->buffers[0].varying_count = 1;
      b.shader->xfb_info->output_count = 1;
      b.shader->xfb_info->outputs[0] = (nir_xfb_output_info){
         .location = VARYING_SLOT_POS,
         .component_mask = 0xf,
      };
   } else if (stage == MESA_SHADER_FRAGMENT) {
      /* A sample whose LOD bias depends on the context */
      nir_def *pos = nir_fmul_imm(&b, nir_load_frag_coord(&b), 1.0 / 64.0);
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 1);
      tex->op = nir_texop_tex;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->coord_components = 2;
      tex->dest_type = nir_type_float32;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord,
                                        nir_trim_vector(&b, pos, 2));
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      BITSET_SET(b.shader->info.textures_used, 0);
      BITSET_SET(b.shader->info.samplers_used, 0);
      b.shader->info.num_textures = 1;
      nir_store_output(&b, &tex->def, zero, .write_mask = 0xf,
                       .src_type = nir_type_float32,
                       .io_semantics.location = FRAG_RESULT_DATA0,
                       .io_semantics.num_slots = 1);
   } else {
      /* Buffer accesses that a robust context has to check */
      b.shader->info.workgroup_size[0] = 1;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.num_ssbos = 1;
      nir_def *offset =
         nir_ishl_imm(&b, nir_channel(&b, nir_load_workgroup_id(&b), 0), 2);
      nir_def *value = nir_load_ssbo(&b, 1, 32, zero, offset, .align_mul = 4);
      nir_store_ssbo(&b, nir_iadd_imm(&b, value, 1), zero, offset,
                     .write_mask = 1, .align_mul = 4);
   }

   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

/* Everything that lowering leaves behind, in one piece */
static struct blob
describe(struct agx_uncompiled_shader *so)
{
   __typeof__(so->info) info;
   memcpy(&info, &so->info, sizeof(info));
   info.fsq_pos = NULL;

   struct blob blob;
   blob_init(&blob);
   blob_write_uint32(&blob, so->type);
   blob_write_bytes(&blob, &info, sizeof(info));
   blob_write_uint8(&blob, so->info.fsq_pos != NULL);
   if (so->info.fsq_pos)
      blob_write_bytes(&blob, so->info.fsq_pos, sizeof(*so->info.fsq_pos));
   blob_write_uint8(&blob, so->uses_bindless_samplers);
   blob_write_uint8(&blob, so->has_xfb_info);
   blob_write_bytes(&blob, so->xfb_strides, sizeof(so->xfb_strides));
   blob_write_uint32(&blob, so->source_hash);
   blob_write_bytes(&blob, so->nir_blake3, sizeof(so->nir_blake3));
   blob_write_bytes(&blob, so->serialized_nir.data, so->serialized_nir.size);
   CHECK(!blob.out_of_memory);
   return blob;
}

static const mesa_shader_stage stages[] = {
   MESA_SHADER_VERTEX,
   MESA_SHADER_FRAGMENT,
   MESA_SHADER_COMPUTE,
};

struct start {
   struct blob shaders[ARRAY_SIZE(stages)];
   unsigned nr_variants;
};

/* Start the driver, create one shader of each stage and describe them */
static struct start
start_driver(const struct pipe_screen_config *config, unsigned flags)
{
   struct start start = {0};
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

   struct pipe_context *pipe = screen->context_create(screen, NULL, flags);
   CHECK(pipe);

   nr_hits = nr_misses = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(stages); ++i) {
      nir_shader *nir = build_shader(stages[i]);
      const struct pipe_shader_state state = {
         .type = PIPE_SHADER_IR_NIR,
         .ir.nir = nir,
      };
      const struct pipe_compute_state compute = {
         .ir_type = PIPE_SHADER_IR_NIR,
         .prog = nir,
      };
      struct agx_uncompiled_shader *so =
         stages[i] == MESA_SHADER_VERTEX ? pipe->create_vs_state(pipe, &state)
         : stages[i] == MESA_SHADER_FRAGMENT
            ? pipe->create_fs_state(pipe, &state)
            : pipe->create_compute_state(pipe, &compute);
      CHECK(so);
      agx_shader_wait_ready(so);

      CHECK(so->type == stages[i]);
      CHECK((so->info.fsq_pos != NULL) == (stages[i] == MESA_SHADER_VERTEX));
      CHECK(so->has_xfb_info == (stages[i] == MESA_SHADER_VERTEX));
      start.shaders[i] = describe(so);
      start.nr_variants += _mesa_hash_table_num_entries(so->variants);

      if (stages[i] == MESA_SHADER_VERTEX)
         pipe->delete_vs_state(pipe, so);
      else if (stages[i] == MESA_SHADER_FRAGMENT)
         pipe->delete_fs_state(pipe, so);
      else
         pipe->delete_compute_state(pipe, so);
   }

   disk_cache_wait_for_idle(cache);
   pipe->destroy(pipe);
   screen->destroy(screen);
   close(fd);
   return start;
}

static bool
same_shader(const struct start *a, const struct start *b, unsigned i)
{
   return a->shaders[i].size == b->shaders[i].size &&
          !memcmp(a->shaders[i].data, b->shaders[i].data, a->shaders[i].size);
}

static void
finish(struct start *start)
{
   for (unsigned i = 0; i < ARRAY_SIZE(stages); ++i)
      blob_finish(&start->shaders[i]);
}

/* What blob_put_compressed() hands to mem_put() */
static uint8_t *
unpack(unsigned entry, uint32_t *size)
{
   memcpy(size, entries[entry].data, sizeof(*size));
   uint8_t *data = malloc(*size);
   CHECK(data);
   CHECK(util_compress_inflate((uint8_t *)entries[entry].data + sizeof(*size),
                               entries[entry].size - sizeof(*size), data,
                               *size));
   return data;
}

static void
pack(unsigned entry, const uint8_t *data, uint32_t size)
{
   const size_t max = util_compress_max_compressed_len(size);
   uint8_t *packed = malloc(sizeof(size) + max);
   CHECK(packed);
   memcpy(packed, &size, sizeof(size));
   const size_t packed_size =
      util_compress_deflate(data, size, packed + sizeof(size), max);
   CHECK(packed_size);
   free(entries[entry].data);
   entries[entry].data = packed;
   entries[entry].size = sizeof(size) + packed_size;
}

/* An entry that unpacks well, but in which one bit changed or the end is
 * missing, must be lowered again. */
static void
test_damaged_entries(const struct pipe_screen_config *config,
                     const struct start *first, unsigned stored)
{
   typedef __typeof__(((struct agx_uncompiled_shader *)NULL)->info) info_t;
   const unsigned flips = 32;
   unsigned tried = 0, used = 0;

   for (unsigned i = 0; i < stored; ++i) {
      uint32_t size;
      uint8_t *good = unpack(i, &size);

      /* A lowered shader's entry holds a hash and then its info. */
      unsigned stage = 0;
      while (stage < ARRAY_SIZE(stages) &&
             (size < BLAKE3_KEY_LEN + sizeof(info_t) ||
              memcmp(good + BLAKE3_KEY_LEN,
                     first->shaders[stage].data + sizeof(uint32_t),
                     sizeof(info_t))))
         stage++;

      for (unsigned f = 0; stage < ARRAY_SIZE(stages) && f <= flips; ++f) {
         const uint32_t at = (uint64_t)(size - 1) * f / (flips - 1);
         if (f < flips) {
            good[at] ^= 1;
            pack(i, good, size);
            good[at] ^= 1;
         } else {
            pack(i, good, size - size / 4);
         }

         /* The lookup finds the damaged entry first, so drop what is stored. */
         struct start start = start_driver(config, 0);
         tried++;
         if (nr_entries == stored || !same_shader(first, &start, stage)) {
            fprintf(stderr, "damaged entry used: stage %u, %s %u of %u\n",
                    stage, f < flips ? "byte" : "cut,", at, size);
            used++;
         }
         finish(&start);
         while (nr_entries > stored)
            free(entries[--nr_entries].data);
      }

      pack(i, good, size);
      free(good);
   }

   printf("damaged entries: %u, used: %u\n", tried, used);
   CHECK(tried == ARRAY_SIZE(stages) * (flips + 1) && !used);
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

   struct start first = start_driver(&config, 0);
   const unsigned stored = nr_entries;
   printf("first start: %u shader variants, %u entries stored\n",
          first.nr_variants, stored);

   /* Each lowered shader is stored next to its variants. */
   CHECK(stored == first.nr_variants + ARRAY_SIZE(stages));

   struct start second = start_driver(&config, 0);
   printf("second start: %u from the cache, %u missing\n", nr_hits, nr_misses);
   CHECK(nr_hits == stored && nr_misses == 0 && nr_entries == stored);
   for (unsigned i = 0; i < ARRAY_SIZE(stages); ++i)
      CHECK(same_shader(&first, &second, i));
   finish(&second);

   test_damaged_entries(&config, &first, stored);

   /* Contexts that lower a shader in another way must not share it. */
   static const unsigned flags[] = {
      PIPE_CONTEXT_ROBUST_BUFFER_ACCESS,
      PIPE_CONTEXT_NO_LOD_BIAS,
   };
   static const unsigned differs[] = {2, 1};
   for (unsigned f = 0; f < ARRAY_SIZE(flags); ++f) {
      struct start other = start_driver(&config, flags[f]);
      CHECK(nr_misses >= ARRAY_SIZE(stages));
      CHECK(!same_shader(&first, &other, differs[f]));
      finish(&other);
   }

   /* Damage every entry: all shaders must be lowered again. */
   for (unsigned i = 0; i < nr_entries; ++i)
      entries[i].size /= 2;
   second = start_driver(&config, 0);
   for (unsigned i = 0; i < ARRAY_SIZE(stages); ++i)
      CHECK(same_shader(&first, &second, i));
   finish(&second);
   finish(&first);

   for (unsigned i = 0; i < nr_entries; ++i)
      free(entries[i].data);
   driDestroyOptionCache(&dinfo);
   return 0;
}
