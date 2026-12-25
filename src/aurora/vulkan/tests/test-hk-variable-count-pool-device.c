/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * Descriptor pools for sets with a variable descriptor count (run under the
 * no-op DRM shim, one run per chip).
 *
 * vkAllocateDescriptorSets() may not run out of pool memory while the sets fit
 * what the pool was created for, if no set was ever freed. Create pools for
 * exactly the sets of each case, and allocate all of them.
 */
#include "util/macros.h"

#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <vulkan/vulkan_core.h>

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vk_icdGetInstanceProcAddr(VkInstance instance, const char *pName);

static VkDevice device;
static PFN_vkGetDeviceProcAddr gdpa;
#define PROC(name) ((PFN_vk##name)gdpa(device, "vk" #name))

/* Every set has one uniform buffer if "uniform" is set, then a binding of
 * "type" with a variable count: "count" descriptors in the first "filled"
 * sets, none in the others. */
static const struct {
   const char *name;
   VkDescriptorType type;
   uint32_t sets, filled, count;
   bool uniform;
} cases[] = {
   {"one set of 170 storage images", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, 1,
    170, false},
   {"1000 sets of one texture", VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1000, 1000, 1,
    false},
   {"1000 sets, one with a texture", VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1000, 1,
    1, true},
};

static bool
allocate_all(unsigned c, VkDescriptorPoolCreateFlags flags,
             VkDescriptorPool *pool)
{
   const VkDescriptorSetLayoutBinding bindings[] = {
      {
         .binding = 0,
         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
         .descriptorCount = cases[c].uniform,
         .stageFlags = VK_SHADER_STAGE_ALL,
      },
      {
         .binding = 1,
         .descriptorType = cases[c].type,
         .descriptorCount = cases[c].count,
         .stageFlags = VK_SHADER_STAGE_ALL,
      },
   };
   const VkDescriptorBindingFlags binding_flags[] = {
      0,
      VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT,
   };
   const VkDescriptorSetLayoutBindingFlagsCreateInfo flags_info = {
      .sType =
         VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
      .bindingCount = ARRAY_SIZE(binding_flags),
      .pBindingFlags = binding_flags,
   };
   const VkDescriptorSetLayoutCreateInfo layout_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .pNext = &flags_info,
      .bindingCount = ARRAY_SIZE(bindings),
      .pBindings = bindings,
   };
   VkDescriptorSetLayout layout;
   CHECK(PROC(CreateDescriptorSetLayout)(device, &layout_info, NULL,
                                         &layout) == VK_SUCCESS);

   const VkDescriptorPoolSize sizes[] = {
      {cases[c].type, cases[c].filled * cases[c].count},
      {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, cases[c].sets},
   };
   const VkDescriptorPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .flags = flags,
      .maxSets = cases[c].sets,
      .poolSizeCount = cases[c].uniform ? 2 : 1,
      .pPoolSizes = sizes,
   };
   CHECK(PROC(CreateDescriptorPool)(device, &pool_info, NULL, pool) ==
         VK_SUCCESS);

   VkResult result = VK_SUCCESS;
   uint32_t allocated = 0;
   while (allocated < cases[c].sets) {
      const uint32_t count = allocated < cases[c].filled ? cases[c].count : 0;
      const VkDescriptorSetVariableDescriptorCountAllocateInfo variable = {
         .sType =
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_ALLOCATE_INFO,
         .descriptorSetCount = 1,
         .pDescriptorCounts = &count,
      };
      const VkDescriptorSetAllocateInfo info = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .pNext = &variable,
         .descriptorPool = *pool,
         .descriptorSetCount = 1,
         .pSetLayouts = &layout,
      };
      VkDescriptorSet set;
      result = PROC(AllocateDescriptorSets)(device, &info, &set);
      if (result != VK_SUCCESS)
         break;
      allocated++;
   }

   const bool ok = allocated == cases[c].sets;
   printf("%s %s%s: %u of %u sets, result %d\n", ok ? "ok  " : "FAIL",
          cases[c].name, flags ? ", sets can be freed" : "", allocated,
          cases[c].sets, result);
   PROC(DestroyDescriptorSetLayout)(device, layout, NULL);
   return ok;
}

int
main(void)
{
   PFN_vkGetInstanceProcAddr gipa = vk_icdGetInstanceProcAddr;
   PFN_vkCreateInstance create_instance =
      (PFN_vkCreateInstance)gipa(VK_NULL_HANDLE, "vkCreateInstance");
   const VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .apiVersion = VK_API_VERSION_1_3,
   };
   const VkInstanceCreateInfo instance_info = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   VkInstance instance;
   CHECK(create_instance(&instance_info, NULL, &instance) == VK_SUCCESS);
#define IPROC(name) ((PFN_vk##name)gipa(instance, "vk" #name))
   uint32_t count = 1;
   VkPhysicalDevice pdev;
   CHECK(IPROC(EnumeratePhysicalDevices)(instance, &count, &pdev) >=
            VK_SUCCESS && count == 1);

   const float priority = 1.0f;
   const VkDeviceQueueCreateInfo queue = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueCount = 1,
      .pQueuePriorities = &priority,
   };
   const VkPhysicalDeviceVulkan12Features f12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .descriptorIndexing = VK_TRUE,
      .descriptorBindingVariableDescriptorCount = VK_TRUE,
      .runtimeDescriptorArray = VK_TRUE,
   };
   const VkDeviceCreateInfo device_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &f12,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &queue,
   };
   CHECK(IPROC(CreateDevice)(pdev, &device_info, NULL, &device) == VK_SUCCESS);
   gdpa = IPROC(GetDeviceProcAddr);

   /* Keep every pool to the end: the memory of a destroyed one could be used
    * again for a smaller pool, which would then have room to spare. */
   VkDescriptorPool pools[ARRAY_SIZE(cases)][2];
   bool ok = true;
   for (unsigned c = 0; c < ARRAY_SIZE(cases); ++c) {
      ok &= allocate_all(c, 0, &pools[c][0]);
      ok &= allocate_all(c, VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,
                         &pools[c][1]);
   }

   for (unsigned c = 0; c < ARRAY_SIZE(cases); ++c) {
      for (unsigned i = 0; i < 2; ++i)
         PROC(DestroyDescriptorPool)(device, pools[c][i], NULL);
   }
   IPROC(DestroyDevice)(device, NULL);
   IPROC(DestroyInstance)(instance, NULL);
   return !ok;
}
