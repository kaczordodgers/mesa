/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include <gtest/gtest.h>
#include "agx_test.h"
extern "C" {
#include "compiler/nir/nir_builder.h"
#include "agx_compile.h"
}

/* A 16-bit shift left by a constant has to compile for every count, also when
 * the shift is part of a larger expression. */

enum shape { SHIFT, SHIFT_MASKED, SHIFT_OR, SHIFT_ADD, SHIFT_UNIFORM };

static bool
compiles(enum agx_chip chip, enum shape shape, unsigned count,
         unsigned *instrs = NULL)
{
   nir_builder n = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "half shift left");
   nir_builder *b = &n;
   b->shader->info.workgroup_size[0] = 1;
   b->shader->info.workgroup_size[1] = 1;
   b->shader->info.workgroup_size[2] = 1;

   nir_def *base = agx_test_load_preamble(b, 1, 64, 0);
   nir_def *id = nir_channel(b, nir_load_global_invocation_id(b, 32), 0);
   nir_def *address = nir_iadd(b, base, nir_u2u64(b, nir_ishl_imm(b, id, 2)));
   nir_def *v = nir_load_global(b, 2, 16, address, .align_mul = 4);
   nir_def *x = nir_channel(b, v, 0), *y = nir_channel(b, v, 1);

   if (shape == SHIFT_UNIFORM)
      x = agx_test_load_preamble(b, 1, 16, 4);

   nir_def *r = shape == SHIFT_MASKED
                   ? nir_ishl_imm(b, nir_iand_imm(b, x, 0xff), count)
                   : nir_ishl_imm(b, x, count);
   if (shape == SHIFT_OR)
      r = nir_ior(b, r, y);
   else if (shape == SHIFT_ADD)
      r = nir_iadd(b, r, y);
   nir_store_global(b, r, address, .align_mul = 4);

   agx_preprocess_nir_native(b->shader, chip);
   struct agx_shader_key key = {};
   key.reserved_preamble = 8;
   key.no_preamble = true;
   key.promote_constants = true;
   agx_device_key_set_target(&key.dev, chip);

   struct agx_shader_part part = {};
   bool ok = agx_compile_shader_nir(b->shader, &key, &part);
   if (instrs)
      *instrs = part.info.stats.instrs;
   free(part.binary);
   ralloc_free(b->shader);
   return ok;
}

TEST(AGX3HalfShiftLeft, EveryConstantCountCompiles)
{
   for (enum agx_chip chip : {AGX_CHIP_G15G, AGX_CHIP_G16G, AGX_CHIP_G17P,
                              AGX_CHIP_G17G, AGX_CHIP_G18G}) {
      for (enum shape shape : {SHIFT, SHIFT_MASKED, SHIFT_OR, SHIFT_ADD}) {
         for (unsigned count = 1; count <= 15; ++count) {
            EXPECT_TRUE(compiles(chip, shape, count))
               << agx_chip_name(chip) << " shape " << shape << " count "
               << count << ": " << agx3_last_pack_refusal();
         }
      }
   }
}

/* The native shift of a uniform takes every constant count, so the count needs
 * no register of its own. */
TEST(AGX3HalfShiftLeft, UniformKeepsItsImmediateCount)
{
   for (enum agx_chip chip : {AGX_CHIP_G15G, AGX_CHIP_G16G, AGX_CHIP_G17P,
                              AGX_CHIP_G17G}) {
      unsigned eight = 0, nine = 0;
      EXPECT_TRUE(compiles(chip, SHIFT_UNIFORM, 8, &eight));
      EXPECT_TRUE(compiles(chip, SHIFT_UNIFORM, 9, &nine));
      EXPECT_EQ(eight, nine) << agx_chip_name(chip);
   }
}
