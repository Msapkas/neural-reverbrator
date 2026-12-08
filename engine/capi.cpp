// C interface to the engine, for Python (ctypes).
#include "nv_engine.hpp"

#define NV_API extern "C" __declspec(dllexport)

// Returns null if the weights do not load.
NV_API nv::Vae* nv_create(const void* data, size_t size) {
	try {
		nv::Vae* vae = new nv::Vae;
		if (vae->load(data, size))
			return vae;
		delete vae;
	}
	catch (...) {
	}
	return nullptr;
}

NV_API void nv_destroy(nv::Vae* vae) {
	delete vae;
}

NV_API void nv_reset(nv::Vae* vae) {
	vae->reset();
}

NV_API int nv_hop(nv::Vae* vae) {
	return vae->hop();
}

NV_API int nv_latent(nv::Vae* vae) {
	return vae->latent();
}

// n must be a multiple of nv_hop().
NV_API void nv_process(nv::Vae* vae, const float* in, float* out, int n,
                       const float* scale, const float* offset) {
	for (int i = 0; i + vae->hop() <= n; i += vae->hop())
		vae->process(in + i, out + i, scale, offset);
}
