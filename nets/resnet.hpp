#pragma once
// ResNet-20 for CIFAR-10, as in He et al. 2016, section 4.2: a convolution, three stages of three blocks with 16, 32 and
// 64 channels on 32 x 32, 16 x 16 and 8 x 8 pixels, the mean over the pixels, a linear layer. 0.27 million parameters.
//
// A block: convolution, batch normalization, ReLU, convolution, batch normalization, plus its input, ReLU. Where a stage
// begins, the first convolution takes every second pixel, and so does the shortcut, which fills the new channels with
// zeros (option A of the paper): the shortcuts have no weights. The convolutions have no bias, as the batch
// normalization after them would take it away.
//
// With posits of up to 16 bits and a wider optimizer, the batch normalizations keep the few numbers of every channel in the
// type of the optimizer (wide_channels), as networks in narrow floats do it too. scale_tensors() works as in the other nets
#include <algorithm>
#include <cmath>
#include <memory>
#include <type_traits>
#include <vector>
#include <positnn/positnn>

namespace resnet {

template<class V> constexpr bool is_float = std::is_floating_point_v<V>;

// The mean of n numbers, x[0], x[step], ...: for posits exact in the quire and rounded once, for floats in double
template<class V> V mean_of(V const* x, std::size_t const n, std::size_t const step) {
	if constexpr (is_float<V>) {
		double sum = 0;
		for (std::size_t i = 0; i < n; ++i) sum += double(x[i * step]);
		return V(sum / double(n));
	}
	else {
		const V part(1.0 / double(n));                       // a power of two in the network: exact in every posit used here
		Quire<V::nbits, V::es> q;
		for (std::size_t i = 0; i < n; ++i) q += Quire_mul(x[i * step], part);
		return to_posit(q);
	}
}

// [N, C, H, W] to [N, C]: the mean over the pixels. A scale stays as it is
template<class V> StdTensor<V> pool(StdTensor<V> const& x) {
	const std::size_t images = x.shape()[0], channels = x.shape()[1], places = x.shape()[2] * x.shape()[3];
	StdTensor<V> y({ images, channels });
	parallel_for(images, [&](std::size_t const b) {
		for (std::size_t c = 0; c < channels; ++c) y[b * channels + c] = mean_of(x.data() + (b * channels + c) * places, places, 1);
	});
	y.set_exponent(x.exponent());
	return y;
}

// The way back: every pixel gets the number of its channel times factor, rounded once
template<class V> StdTensor<V> unpool(StdTensor<V> const& d, std::vector<std::size_t> const& shape, double const factor) {
	const std::size_t images = shape[0], channels = shape[1], places = shape[2] * shape[3];
	const V part(factor);
	StdTensor<V> x(shape);
	parallel_for(images, [&](std::size_t const b) {
		for (std::size_t c = 0; c < channels; ++c) {
			const V share = d[b * channels + c] * part;
			for (std::size_t p = 0; p < places; ++p) x[(b * channels + c) * places + p] = share;
		}
	});
	x.set_exponent(d.exponent());
	return x;
}

// x + y, rounded once. Tensors with scales: in the next wider type, and then with a scale that suits the sum
template<class V> StdTensor<V> plus(StdTensor<V> x, StdTensor<V> const& y, bool const scaling) {
	if constexpr (!is_float<V>) if (scaling) {
		using W = scale::Wide<V>;
		const int exponent = std::max(x.exponent(), y.exponent());
		StdTensor<W> sum = scale::with_exponent<W>(x, exponent);
		sum += scale::with_exponent<W>(y, exponent);
		return scale::scaled<V>(sum);
	}
	x += y;
	return x;
}

// The shortcut of option A: every second pixel, the channels from `in` to `out` zero
template<class V> StdTensor<V> shortcut(StdTensor<V> const& x, std::size_t const out, std::size_t const stride) {
	if (stride == 1 && x.shape()[1] == out) return x;
	const std::size_t images = x.shape()[0], in = x.shape()[1], h = x.shape()[2], w = x.shape()[3], H = (h + stride - 1) / stride, W = (w + stride - 1) / stride;
	StdTensor<V> y({ images, out, H, W });
	y.set(V(0));
	for (std::size_t b = 0; b < images; ++b) for (std::size_t c = 0; c < in; ++c) for (std::size_t i = 0; i < H; ++i) for (std::size_t j = 0; j < W; ++j)
		y[((b * out + c) * H + i) * W + j] = x[((b * in + c) * h + i * stride) * w + j * stride];
	y.set_exponent(x.exponent());
	return y;
}
template<class V> StdTensor<V> shortcut_back(StdTensor<V> const& d, std::vector<std::size_t> const& shape, std::size_t const stride) {
	if (stride == 1 && d.shape()[1] == shape[1]) return d;
	const std::size_t images = shape[0], in = shape[1], h = shape[2], w = shape[3], out = d.shape()[1], H = d.shape()[2], W = d.shape()[3];
	StdTensor<V> x(shape);
	x.set(V(0));
	for (std::size_t b = 0; b < images; ++b) for (std::size_t c = 0; c < in; ++c) for (std::size_t i = 0; i < H; ++i) for (std::size_t j = 0; j < W; ++j)
		x[((b * in + c) * h + i * stride) * w + j * stride] = d[((b * out + c) * H + i) * W + j];
	x.set_exponent(d.exponent());
	return x;
}

template<class Normalization, class T> void keep_channels_wide(Normalization& bn) {
	if constexpr (!is_float<typename T::Forward>)
		if constexpr (T::Forward::nbits <= 16 && T::Backward::nbits <= 16 && (T::Optimizer::nbits > T::Forward::nbits || T::Optimizer::nbits > T::Backward::nbits)) bn.wide_channels();
}

template<typename T>
class Block : public Layer<typename T::Optimizer> {
public:
	using O = typename T::Optimizer;
	using F = typename T::Forward;
	using B = typename T::Backward;
	using G = typename T::Gradient;

	Block(std::size_t const in, std::size_t const out, std::size_t const stride)
		: out(out), stride(stride), conv1(in, out, 3, stride, 1, 1, false), bn1(out), conv2(out, out, 3, 1, 1, 1, false), bn2(out) {
		this->register_module(conv1); this->register_module(bn1);
		this->register_module(conv2); this->register_module(bn2);
		keep_channels_wide<BatchNorm2d<O, F, B, G>, T>(bn1);
		keep_channels_wide<BatchNorm2d<O, F, B, G>, T>(bn2);
	}
	StdTensor<F> forward(StdTensor<F> const& x) {
		shape = x.shape();
		StdTensor<F> y = relu1.forward(bn1.forward(conv1.forward(x)));
		y = bn2.forward(conv2.forward(y));
		return relu2.forward(plus(std::move(y), shortcut(x, out, stride), this->scaling));
	}
	StdTensor<B> backward(StdTensor<B> d) {
		d = relu2.backward(d);
		StdTensor<B> x = bn2.backward(d);
		x = conv2.backward(x);
		x = relu1.backward(x);
		x = bn1.backward(x);
		x = conv1.backward(x);
		return plus(std::move(x), shortcut_back(d, shape, stride), this->scaling);
	}

private:
	std::size_t out, stride;
	Conv2d<O, F, B, G> conv1;
	BatchNorm2d<O, F, B, G> bn1;
	Conv2d<O, F, B, G> conv2;
	BatchNorm2d<O, F, B, G> bn2;
	ReLU relu1, relu2;
	std::vector<std::size_t> shape;
};

} // namespace resnet

template<typename T>
class Resnet : public Layer<typename T::Optimizer> {
public:
	using O = typename T::Optimizer;
	using F = typename T::Forward;
	using B = typename T::Backward;
	using G = typename T::Gradient;

	Resnet() : conv(3, 16, 3, 1, 1, 1, false), bn(16), fc(64, 10) {
		this->register_module(conv);
		this->register_module(bn);
		resnet::keep_channels_wide<BatchNorm2d<O, F, B, G>, T>(bn);
		std::size_t in = 16;
		for (const std::size_t out : { 16, 32, 64 }) for (int i = 0; i < 3; ++i) {
			blocks.push_back(std::make_unique<resnet::Block<T>>(in, out, i == 0 && out != 16 ? 2 : 1));
			this->register_module(*blocks.back());
			in = out;
		}
		this->register_module(fc);
	}
	void seed(unsigned) {}

	StdTensor<F> forward(StdTensor<F> x) {
		x = relu.forward(bn.forward(conv.forward(x)));
		for (auto& b : blocks) x = b->forward(x);
		shape = x.shape();
		if constexpr (!resnet::is_float<F>) if (this->scaling) return fc.forward(resnet::pool(scale::wide(x)));
		return fc.forward(resnet::pool(x));
	}
	StdTensor<B> backward(StdTensor<B> d) {
		d = fc.backward(d);
		if (this->scaling) {                                  // the share of a pixel goes into the scale, so nothing is rounded
			const int places = int(shape[2] * shape[3]);
			d.set_exponent(d.exponent() - std::ilogb(places));
			d = resnet::unpool(d, shape, std::ldexp(1.0, std::ilogb(places)) / places);
		}
		else d = resnet::unpool(d, shape, 1.0 / double(shape[2] * shape[3]));
		for (std::size_t i = blocks.size(); i-- > 0;) d = blocks[i]->backward(d);
		d = relu.backward(d);
		d = bn.backward(d);
		return conv.backward(d);
	}

private:
	Conv2d<O, F, B, G> conv;
	BatchNorm2d<O, F, B, G> bn;
	ReLU relu;
	std::vector<std::unique_ptr<resnet::Block<T>>> blocks;
	Linear<O, F, B, G> fc;
	std::vector<std::size_t> shape;
};
