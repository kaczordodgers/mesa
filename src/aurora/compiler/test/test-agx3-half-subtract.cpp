/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include <gtest/gtest.h>
#include "agx_test.h"
extern "C" {
#include "compiler/nir/nir_builder.h"
#include "agx_compile.h"
}

/* 16-bit integer arithmetic that ends in a subtraction has to compile: a
 * product with a small negative constant, and a difference where one side is a
 * product. The optimizer turns these into an IADD that subtracts a shifted half
 * or an IMAD with a negated addend. */

enum shape { MUL, MUL_SUB, SUB_MUL, MUL_SUB_MUL };

static bool
compiles(enum agx_chip chip, enum shape shape, int k)
{
   nir_builder n = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "half subtract");
   nir_builder *b = &n;
   b->shader->info.workgroup_size[0] = 1;
   b->shader->info.workgroup_size[1] = 1;
   b->shader->info.workgroup_size[2] = 1;

   nir_def *base = agx_test_load_preamble(b, 1, 64, 0);
   nir_def *id = nir_channel(b, nir_load_global_invocation_id(b, 32), 0);
   nir_def *address = nir_iadd(b, base, nir_u2u64(b, nir_ishl_imm(b, id, 2)));
   nir_def *v = nir_load_global(b, 2, 16, address, .align_mul = 4);
   nir_def *x = nir_channel(b, v, 0), *y = nir_channel(b, v, 1);

   nir_def *r = nir_imul(b, x, nir_imm_intN_t(b, k, 16));
   if (shape == MUL_SUB)
      r = nir_isub(b, r, y);
   else if (shape == SUB_MUL)
      r = nir_isub(b, y, r);
   else if (shape == MUL_SUB_MUL)
      r = nir_isub(b, r, nir_imul(b, y, nir_imm_intN_t(b, 43, 16)));
   nir_store_global(b, r, address, .align_mul = 4);

   agx_preprocess_nir_native(b->shader, chip);
   struct agx_shader_key key = {};
   key.reserved_preamble = 4;
   key.no_preamble = true;
   key.promote_constants = true;
   agx_device_key_set_target(&key.dev, chip);

   struct agx_shader_part part = {};
   bool ok = agx_compile_shader_nir(b->shader, &key, &part);
   free(part.binary);
   ralloc_free(b->shader);
   return ok;
}

TEST(AGX3HalfSubtract, SmallFactorsCompile)
{
   for (enum agx_chip chip : {AGX_CHIP_G15G, AGX_CHIP_G16G, AGX_CHIP_G17P,
                              AGX_CHIP_G17G, AGX_CHIP_G18G}) {
      for (enum shape shape : {MUL, MUL_SUB, SUB_MUL, MUL_SUB_MUL}) {
         for (int k = -20; k <= 100; ++k) {
            EXPECT_TRUE(compiles(chip, shape, k))
               << agx_chip_name(chip) << " shape " << shape << " factor " << k
               << ": " << agx3_last_pack_refusal();
         }
      }
   }
}
