// Streaming inference for the Neural Reverbrator autoencoder.
//
// Plain C++11 with no dependencies, shared by the Python DLL and the VCV Rack
// module. It mirrors neuralverb/model.py and processes one frame of `hop()`
// samples at a time. All memory is allocated in load().
//
// Signals are stored as [time][channel], so a convolution window is one
// contiguous run of floats.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#if defined(__SSE__)
#include <xmmintrin.h>
#endif

namespace nv {

typedef std::vector<float> Buffer;

// Reads the weight file written by neuralverb/export.py (little-endian).
class Reader {
public:
	Reader(const void* data, size_t size)
		: p_(static_cast<const uint8_t*>(data)), left_(size), ok_(true) {}

	bool ok() const { return ok_; }
	bool finished() const { return ok_ && left_ == 0; }
	void fail() { ok_ = false; }

	uint32_t u32() {
		uint32_t v = 0;
		bytes(&v, sizeof v);
		return v;
	}

	void bytes(void* out, size_t n) {
		if (!ok_ || n > left_) {
			ok_ = false;
			return;
		}
		std::memcpy(out, p_, n);
		p_ += n;
		left_ -= n;
	}

	// The next tensor must have exactly this name and shape.
	Buffer tensor(const std::string& name, const std::vector<uint32_t>& shape) {
		uint32_t length = u32();
		if (length != name.size())
			ok_ = false;
		std::string found(name.size(), '\0');
		if (ok_)
			bytes(&found[0], found.size());
		if (found != name || u32() != shape.size())
			ok_ = false;
		size_t count = 1;
		for (size_t i = 0; i < shape.size(); i++) {
			if (u32() != shape[i])
				ok_ = false;
			count *= shape[i];
		}
		Buffer values(count, 0.f);
		bytes(values.data(), count * sizeof(float));
		return values;
	}

private:
	const uint8_t* p_;
	size_t left_;
	bool ok_;
};

inline void leakyRelu(const float* in, float* out, int n) {
	for (int i = 0; i < n; i++)
		out[i] = in[i] > 0.f ? in[i] : 0.2f * in[i];
}

inline float sigmoid(float x) {
	return 1.f / (1.f + std::exp(-x));
}

// y = M x + bias, the core of every layer.
//
// Outputs are computed in groups of 16 (then 4, then 1) that stay in registers
// while x is walked once, and the weights are stored in that order.
class Matrix {
public:
	// dense is row-major [out][in].
	void load(const Buffer& dense, int out, int in) {
		out_ = out;
		in_ = in;
		weight_.clear();
		weight_.reserve(dense.size());
		for (int o = 0; o < out;) {
			const int group = groupSize(out - o);
			for (int j = 0; j < in; j++)
				for (int g = 0; g < group; g++)
					weight_.push_back(dense[size_t(o + g) * in + j]);
			o += group;
		}
	}

	void apply(const float* __restrict x, const float* bias,
	           float* __restrict y) const {
		const float* w = weight_.data();
		int o = 0;
#if defined(__SSE__)
		for (; o + 16 <= out_; o += 16) {
			__m128 a = _mm_loadu_ps(bias + o), b = _mm_loadu_ps(bias + o + 4);
			__m128 c = _mm_loadu_ps(bias + o + 8), d = _mm_loadu_ps(bias + o + 12);
			for (int j = 0; j < in_; j++, w += 16) {
				const __m128 v = _mm_set1_ps(x[j]);
				a = _mm_add_ps(a, _mm_mul_ps(v, _mm_loadu_ps(w)));
				b = _mm_add_ps(b, _mm_mul_ps(v, _mm_loadu_ps(w + 4)));
				c = _mm_add_ps(c, _mm_mul_ps(v, _mm_loadu_ps(w + 8)));
				d = _mm_add_ps(d, _mm_mul_ps(v, _mm_loadu_ps(w + 12)));
			}
			_mm_storeu_ps(y + o, a);
			_mm_storeu_ps(y + o + 4, b);
			_mm_storeu_ps(y + o + 8, c);
			_mm_storeu_ps(y + o + 12, d);
		}
		for (; o + 4 <= out_; o += 4) {
			__m128 a = _mm_loadu_ps(bias + o);
			for (int j = 0; j < in_; j++, w += 4)
				a = _mm_add_ps(a, _mm_mul_ps(_mm_set1_ps(x[j]), _mm_loadu_ps(w)));
			_mm_storeu_ps(y + o, a);
		}
#endif
		// Portable path, also used for left-over outputs.
		while (o < out_) {
			const int group = groupSize(out_ - o);
			for (int g = 0; g < group; g++) {
				float sum = bias[o + g];
				for (int j = 0; j < in_; j++)
					sum += x[j] * w[size_t(j) * group + g];
				y[o + g] = sum;
			}
			w += size_t(group) * in_;
			o += group;
		}
	}

private:
	static int groupSize(int left) { return left >= 16 ? 16 : left >= 4 ? 4 : 1; }

	int out_ = 0, in_ = 0;
	Buffer weight_;
};

// Causal convolution that keeps its past between frames.
class Conv {
public:
	void load(Reader& r, const std::string& name, int in, int out, int kernel,
	          int stride, int inFrames) {
		in_ = in;
		out_ = out;
		kernel_ = kernel;
		stride_ = stride;
		inFrames_ = inFrames;
		outFrames_ = inFrames / stride;
		pad_ = kernel - stride;
		Buffer w = r.tensor(name + ".weight",
		                    {uint32_t(out), uint32_t(in), uint32_t(kernel)});
		bias_ = r.tensor(name + ".bias", {uint32_t(out)});
		// PyTorch stores [out][in][tap]; a window is laid out [tap][in].
		Buffer dense(w.size(), 0.f);
		for (int o = 0; o < out; o++)
			for (int i = 0; i < in; i++)
				for (int k = 0; k < kernel; k++)
					dense[(size_t(o) * kernel + k) * in + i] =
						w[(size_t(o) * in + i) * kernel + k];
		weight_.load(dense, out, kernel * in);
		buffer_.assign(size_t(pad_ + inFrames) * in, 0.f);
		result.assign(size_t(outFrames_) * out, 0.f);
	}

	void reset() { std::fill(buffer_.begin(), buffer_.end(), 0.f); }

	const float* process(const float* in) {
		float* past = buffer_.data();
		std::memcpy(past + size_t(pad_) * in_, in,
		            size_t(inFrames_) * in_ * sizeof(float));
		for (int t = 0; t < outFrames_; t++)
			weight_.apply(past + size_t(t) * stride_ * in_, bias_.data(),
			              result.data() + size_t(t) * out_);
		std::memmove(past, past + size_t(inFrames_) * in_,
		             size_t(pad_) * in_ * sizeof(float));
		return result.data();
	}

	Buffer result;

private:
	int in_, out_, kernel_, stride_, inFrames_, outFrames_, pad_;
	Matrix weight_;
	Buffer bias_, buffer_;
};

// nn.GRU for one time step, plus the residual connection of CausalGRU.
class Gru {
public:
	void load(Reader& r, const std::string& name, int size) {
		size_ = size;
		const uint32_t n = size, n3 = 3 * size;
		wi_.load(r.tensor(name + ".weight_ih_l0", {n3, n}), n3, n);
		wh_.load(r.tensor(name + ".weight_hh_l0", {n3, n}), n3, n);
		bi_ = r.tensor(name + ".bias_ih_l0", {n3});
		bh_ = r.tensor(name + ".bias_hh_l0", {n3});
		hidden_.assign(n, 0.f);
		input_.assign(n3, 0.f);
		recurrent_.assign(n3, 0.f);
	}

	void reset() { std::fill(hidden_.begin(), hidden_.end(), 0.f); }

	// x is updated in place to x + new hidden state.
	void process(float* x) {
		const int n = size_;
		wi_.apply(x, bi_.data(), input_.data());
		wh_.apply(hidden_.data(), bh_.data(), recurrent_.data());
		// Rows are stacked reset, update, new.
		for (int i = 0; i < n; i++) {
			const float r = sigmoid(input_[i] + recurrent_[i]);
			const float z = sigmoid(input_[n + i] + recurrent_[n + i]);
			const float h = std::tanh(input_[2 * n + i] + r * recurrent_[2 * n + i]);
			hidden_[i] = (1.f - z) * h + z * hidden_[i];
			x[i] += hidden_[i];
		}
	}

private:
	int size_;
	Matrix wi_, wh_;
	Buffer bi_, bh_, hidden_, input_, recurrent_;
};

class Residual {
public:
	void load(Reader& r, const std::string& name, int channels, int frames) {
		conv_.load(r, name + ".conv.conv", channels, channels, 5, 1, frames);
		mix_.load(r, name + ".mix", channels, channels, 1, 1, frames);
		scratch_.assign(size_t(channels) * frames, 0.f);
	}

	void reset() {
		conv_.reset();
		mix_.reset();
	}

	// x is updated in place.
	void process(float* x) {
		const int n = int(scratch_.size());
		leakyRelu(x, scratch_.data(), n);
		const float* y = conv_.process(scratch_.data());
		leakyRelu(y, scratch_.data(), n);
		const float* m = mix_.process(scratch_.data());
		for (int i = 0; i < n; i++)
			x[i] += m[i];
	}

private:
	Conv conv_, mix_;
	Buffer scratch_;
};

class Upsample {
public:
	void load(Reader& r, const std::string& name, int in, int out, int stride,
	          int inFrames) {
		out_ = out;
		stride_ = stride;
		inFrames_ = inFrames;
		conv_.load(r, name + ".conv.conv", in, out * stride, 3, 1, inFrames);
		scratch_.assign(size_t(in) * inFrames, 0.f);
		result.assign(size_t(out) * stride * inFrames, 0.f);
	}

	void reset() { conv_.reset(); }

	float* process(const float* x) {
		leakyRelu(x, scratch_.data(), int(scratch_.size()));
		const float* y = conv_.process(scratch_.data());
		for (int t = 0; t < inFrames_; t++)
			for (int c = 0; c < out_; c++)
				for (int j = 0; j < stride_; j++)
					result[size_t(t * stride_ + j) * out_ + c] =
						y[size_t(t) * out_ * stride_ + c * stride_ + j];
		return result.data();
	}

	Buffer result;

private:
	int out_, stride_, inFrames_;
	Conv conv_;
	Buffer scratch_;
};

class Vae {
public:
	// Returns false (and stays unusable) if the data does not match.
	bool load(const void* data, size_t size) {
		loaded_ = false;
		Reader r(data, size);
		char magic[4] = {};
		r.bytes(magic, 4);
		if (std::memcmp(magic, "NVAE", 4) != 0 || r.u32() != 1)
			return false;
		latent_ = int(r.u32());
		if (r.u32() != kStages)
			return false;
		hop_ = 1;
		for (int i = 0; i < kStages; i++) {
			strides_[i] = int(r.u32());
			if (strides_[i] < 1 || strides_[i] > 16)
				return false;
			hop_ *= strides_[i];
		}
		for (int i = 0; i <= kStages; i++) {
			channels_[i] = int(r.u32());
			if (channels_[i] < 1 || channels_[i] > 1024)
				return false;
		}
		if (!r.ok() || latent_ < 1 || latent_ > 256)
			return false;

		const int last = channels_[kStages];
		encInput_.load(r, "encoder.input.conv", 1, channels_[0], 7, 1, hop_);
		int frames = hop_;
		for (int i = 0; i < kStages; i++) {
			const std::string stage = "encoder.down." + std::to_string(3 * i);
			const std::string next = "encoder.down." + std::to_string(3 * i + 2);
			encRes_[i].load(r, stage, channels_[i], frames);
			down_[i].load(r, next + ".conv", channels_[i], channels_[i + 1],
			              2 * strides_[i], strides_[i], frames);
			frames /= strides_[i];
		}
		encGru_.load(r, "encoder.gru.gru", last);
		encOutput_.load(r, "encoder.output", last, 2 * latent_, 1, 1, 1);

		decInput_.load(r, "decoder.input.conv", latent_, last, 3, 1, 1);
		decGru_.load(r, "decoder.gru.gru", last);
		for (int j = 0; j < kStages; j++) {
			const int i = kStages - 1 - j;
			up_[j].load(r, "decoder.up." + std::to_string(2 * j), channels_[i + 1],
			            channels_[i], strides_[i], frames);
			frames *= strides_[i];
			decRes_[j].load(r, "decoder.up." + std::to_string(2 * j + 1),
			                channels_[i], frames);
		}
		decOutput_.load(r, "decoder.output.conv", channels_[0], 1, 7, 1, hop_);

		work_.assign(size_t(channels_[0]) * hop_ + last, 0.f);
		z_.assign(latent_, 0.f);
		loaded_ = r.finished();
		return loaded_;
	}

	bool loaded() const { return loaded_; }
	int hop() const { return hop_; }
	int latent() const { return latent_; }

	void reset() {
		if (!loaded_)
			return;
		encInput_.reset();
		encGru_.reset();
		encOutput_.reset();
		decInput_.reset();
		decGru_.reset();
		decOutput_.reset();
		for (int i = 0; i < kStages; i++) {
			encRes_[i].reset();
			down_[i].reset();
			up_[i].reset();
			decRes_[i].reset();
		}
	}

	// One frame of hop() samples. scale and offset have latent() values each.
	// in and out may be the same array.
	void process(const float* in, float* out, const float* scale,
	             const float* offset) {
#if defined(__SSE__)
		// Flush denormals to zero: decaying states would otherwise run slowly.
		const unsigned int mode = _mm_getcsr();
		_mm_setcsr(mode | 0x8040);
#endif
		const int last = channels_[kStages];
		float* h = work_.data();

		const float* x = encInput_.process(in);
		int n = int(encInput_.result.size());
		std::memcpy(h, x, n * sizeof(float));
		for (int i = 0; i < kStages; i++) {
			encRes_[i].process(h);
			leakyRelu(h, h, n);
			const float* y = down_[i].process(h);
			n = int(down_[i].result.size());
			std::memcpy(h, y, n * sizeof(float));
		}
		encGru_.process(h);
		leakyRelu(h, h, last);
		// The first latent() outputs are the mean; the variance is unused here.
		const float* mean = encOutput_.process(h);
		for (int i = 0; i < latent_; i++)
			z_[i] = mean[i] * scale[i] + offset[i];

		float* d = decInput_.result.data();
		decInput_.process(z_.data());
		decGru_.process(d);
		for (int j = 0; j < kStages; j++) {
			d = up_[j].process(d);
			decRes_[j].process(d);
		}
		leakyRelu(d, h, int(up_[kStages - 1].result.size()));
		const float* y = decOutput_.process(h);
		for (int i = 0; i < hop_; i++)
			out[i] = std::tanh(y[i]);
#if defined(__SSE__)
		_mm_setcsr(mode);
#endif
	}

private:
	enum { kStages = 3 };

	bool loaded_ = false;
	int hop_ = 0, latent_ = 0;
	int strides_[kStages] = {};
	int channels_[kStages + 1] = {};
	Conv encInput_, down_[kStages], encOutput_, decInput_, decOutput_;
	Residual encRes_[kStages], decRes_[kStages];
	Upsample up_[kStages];
	Gru encGru_, decGru_;
	Buffer work_, z_;
};

} // namespace nv
