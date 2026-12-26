/* SPDX-License-Identifier: MIT
 *
 * vkCreateBufferView can fail. A buffer that is bound without its view must
 * leave a null descriptor behind, and get its view with a later bind. When the
 * buffer goes away, exactly the views that exist are destroyed.
 */
#include "zink_context.c"

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "%s:%d: FAIL: %s\n", __FILE__, __LINE__, #cond);      \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

#define STAGE  MESA_SHADER_FRAGMENT
#define FORMAT PIPE_FORMAT_R8G8B8A8_UNORM
#define STALE  ((VkBufferView)(uintptr_t)~0)

static bool refuse;
static unsigned refused, destroyed;
static uintptr_t last_view;

static VKAPI_ATTR VkResult VKAPI_CALL
create_buffer_view(VkDevice dev, const VkBufferViewCreateInfo *info,
                   const VkAllocationCallbacks *alloc, VkBufferView *view)
{
   if (refuse) {
      refused++;
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }
   *view = (VkBufferView)++last_view;
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL
destroy_buffer_view(VkDevice dev, VkBufferView view,
                    const VkAllocationCallbacks *alloc)
{
   CHECK((uintptr_t)view >= 1 && (uintptr_t)view <= last_view);
   destroyed++;
}

static void
buffer_barrier(struct zink_context *ctx, struct zink_resource *res,
               VkAccessFlags flags, VkPipelineStageFlags pipeline)
{
}

static void
invalidate_descriptor_state(struct zink_context *ctx, mesa_shader_stage shader,
                            enum zink_descriptor_type type, unsigned start,
                            unsigned count)
{
}

static bool
equals_key(const void *a, const void *b)
{
   return !memcmp(a, b, sizeof(struct zink_bufferview_key));
}

static struct zink_screen *screen;
static struct zink_context *ctx;
static struct zink_resource *res;

static void
setup(void)
{
   zink_descriptor_mode = ZINK_DESCRIPTOR_MODE_LAZY;
   refused = destroyed = 0;
   last_view = 0;

   screen = rzalloc(NULL, struct zink_screen);
   screen->info.have_EXT_non_seamless_cube_map = true;
   screen->info.props.limits.maxTexelBufferElements = 1 << 27;
   screen->format_props_init[FORMAT] = true;
   screen->buffer_barrier = buffer_barrier;
   screen->vk.CreateBufferView = create_buffer_view;
   screen->vk.DestroyBufferView = destroy_buffer_view;

   ctx = rzalloc(screen, struct zink_context);
   ctx->base.screen = &screen->base;
   ctx->bs = rzalloc(screen, struct zink_batch_state);
   ctx->bs->ctx = ctx;
   ctx->invalidate_descriptor_state = invalidate_descriptor_state;
   for (unsigned i = 0; i < 2; i++)
      ctx->di.bindless[i].t.buffer_infos =
         rzalloc_array(screen, VkBufferView, ZINK_MAX_BINDLESS_HANDLES);

   res = rzalloc(screen, struct zink_resource);
   res->base.b.screen = &screen->base;
   res->base.b.target = PIPE_BUFFER;
   res->base.b.format = PIPE_FORMAT_R8_UNORM;
   res->base.b.width0 = 4096;
   res->base.b.bind = PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_SHADER_IMAGE;
   pipe_reference_init(&res->base.b.reference, 1);
   util_range_init(&res->valid_buffer_range);
   res->obj = rzalloc(screen, struct zink_resource_object);
   res->obj->is_buffer = true;
   res->obj->bo = rzalloc(screen, struct zink_bo);
   simple_mtx_init(&res->obj->surface_mtx, mtx_plain);
   _mesa_set_init(&res->obj->surface_cache, NULL, NULL, equals_key);
}

static void
teardown(void)
{
   zink_destroy_resource_surface_cache(screen, &res->obj->surface_cache, true);
   CHECK(last_view && destroyed == last_view);
   util_range_destroy(&res->valid_buffer_range);
   simple_mtx_destroy(&res->obj->surface_mtx);
   ralloc_free(screen);
}

static void
test_sampler_view(void)
{
   const struct pipe_sampler_view templ = {
      .target = PIPE_BUFFER,
      .format = FORMAT,
      .u.buf = {.offset = 256, .size = 1024},
   };
   struct pipe_sampler_view *view =
      zink_create_sampler_view(&ctx->base, &res->base.b, &templ);
   VkBufferView *bound = &ctx->di.t.tbos[STAGE][0];

   *bound = STALE;
   refuse = true;
   zink_set_sampler_views(&ctx->base, STAGE, 0, 1, 0, &view);
   CHECK(refused == 1 && *bound == VK_NULL_HANDLE);

   /* The storage of the buffer is replaced while the view is bound. */
   *bound = STALE;
   rebind_tbo(ctx, STAGE, 0);
   CHECK(refused == 2 && *bound == VK_NULL_HANDLE);

   refuse = false;
   zink_set_sampler_views(&ctx->base, STAGE, 0, 0, 1, NULL);
   zink_set_sampler_views(&ctx->base, STAGE, 0, 1, 0, &view);
   CHECK(*bound == (VkBufferView)last_view);

   zink_set_sampler_views(&ctx->base, STAGE, 0, 0, 1, NULL);
   zink_sampler_view_destroy(&ctx->base, view);
}

static void
test_image(void)
{
   struct pipe_image_view view = {
      .resource = &res->base.b,
      .format = FORMAT,
      .access = PIPE_IMAGE_ACCESS_READ_WRITE,
      .u.buf = {.offset = 256, .size = 1024},
   };
   VkBufferView *bound = &ctx->di.t.texel_images[STAGE][0];

   *bound = STALE;
   refuse = true;
   zink_set_shader_images(&ctx->base, STAGE, 0, 1, 0, &view);
   CHECK(refused == 1 && *bound == VK_NULL_HANDLE);

   /* Another range of the buffer that is already bound. */
   *bound = STALE;
   view.u.buf.offset = 512;
   zink_set_shader_images(&ctx->base, STAGE, 0, 1, 0, &view);
   CHECK(refused == 2 && *bound == VK_NULL_HANDLE);

   *bound = STALE;
   rebind_ibo(ctx, STAGE, 0);
   CHECK(refused == 3 && *bound == VK_NULL_HANDLE);

   refuse = false;
   view.u.buf.offset = 768;
   zink_set_shader_images(&ctx->base, STAGE, 0, 1, 0, &view);
   CHECK(*bound == (VkBufferView)last_view);

   zink_set_shader_images(&ctx->base, STAGE, 0, 0, 1, NULL);
}

static void
test_bindless(bool image)
{
   struct zink_bindless_descriptor bd = {
      .ds = {
         .db = {.offset = 256, .size = 1024, .format = FORMAT},
         .is_buffer = true,
      },
      .handle = ZINK_MAX_BINDLESS_HANDLES + 1,
   };
   VkBufferView *bound =
      &ctx->di.bindless[image].t.buffer_infos[ZINK_BINDLESS_SLOT(bd.handle)];

   CHECK(ZINK_BINDLESS_IS_BUFFER(bd.handle));
   *bound = STALE;
   for (unsigned i = 0; i < 2; i++) {
      refuse = !i;
      if (image)
         bindless_image_write(ctx, &bd, res, PIPE_IMAGE_ACCESS_READ_WRITE);
      else
         bindless_texture_write(ctx, &bd, res);
      CHECK(*bound == (refuse ? VK_NULL_HANDLE : (VkBufferView)last_view));
   }
   CHECK(refused == 1);
}

/* A buffer with many views, where every second one was refused. */
static void
test_many(void)
{
   struct pipe_image_view view = {
      .resource = &res->base.b,
      .format = FORMAT,
      .access = PIPE_IMAGE_ACCESS_READ,
      .u.buf = {.size = 64},
   };
   VkBufferView *bound = &ctx->di.t.texel_images[STAGE][0];

   for (unsigned i = 0; i < 32; i++) {
      refuse = i % 2;
      view.u.buf.offset = 64 * i;
      zink_set_shader_images(&ctx->base, STAGE, 0, 1, 0, &view);
      CHECK(*bound == (refuse ? VK_NULL_HANDLE : (VkBufferView)last_view));
   }
   CHECK(refused == 16 && last_view == 16);

   zink_set_shader_images(&ctx->base, STAGE, 0, 0, 1, NULL);
}

int
main(int argc, char **argv)
{
   /* An argument picks one of the five, otherwise all of them run. */
   const int only = argc > 1 ? atoi(argv[1]) : -1;

   for (int i = 0; i < 5; i++) {
      if (only >= 0 && i != only)
         continue;
      setup();
      if (i == 0)
         test_sampler_view();
      else if (i == 1)
         test_image();
      else if (i < 4)
         test_bindless(i == 3);
      else
         test_many();
      teardown();
   }
   puts("zink buffer views: PASS");
   return 0;
}
